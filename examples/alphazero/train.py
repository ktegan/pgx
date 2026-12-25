# Copyright 2023 The Pgx Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pgx.backgammon import BOARD_DTYPE
from pgx.backgammon import ALL_GAME_POSITIONS
from pgx.backgammon import PLAYER_CHECKERS
from pgx.backgammon import HOME_BOARD_LENGTH
from pydantic import BaseModel, field_validator, ConfigDict
import datetime
import os
import pickle
import time
from functools import lru_cache, partial
from typing import NamedTuple, ClassVar, Optional, List, Tuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy
import mctx
import optax
import pgx
import wandb
from omegaconf import OmegaConf
from pgx.experimental import auto_reset
from pydantic import BaseModel, field_validator, ConfigDict

from examples.checkpointing import SECONDS_PER_HOUR, Checkpointer
from pgx.models.aznet import (AZNet, BACKGAMMON_KERNEL_SHAPE, set_mixed_precision_policy,
                              squeeze_width1_conv_kernels)
from pgx.backgammon import (
    BackgammonTwoPlyStrategy,
    BackgammonFullTurnStrategy,
    SimpleBackgammonEvaluator,
    SimpleBackgammonEvaluatorConfig,
    ACTION_MOVE_LENGTH,
    ACTION_TOTAL_LENGTH,
    DICE_ROLL_LOGITS,
    NUM_DICE_PAIRS,
    NOOP_ACTION_IDX,
    _action_is_noop,
    _move,
    _arr_legal_action_mask,
    _arr_legal_action_mask_details,
    _arr_make_new_boards,
    _calc_win_score,
    _change_turn,
    _make_observation,
    _is_no_contact,
    OFF_IDX,
    START_POSITIONS,
    BOARD_LENGTH,
    HOME_BOARD_LENGTH,
    ALL_GAME_POSITIONS,
    BOARD_DTYPE,
)
from pgx._src.struct import dataclass, field
from pgx._src.types import Array
import pgx.core as core

# Initialize distributed environment safely
try:
    jax.distributed.initialize()
except Exception:
    pass

devices = jax.local_devices()
num_devices = len(devices)

# utility of each outcome channel [W3 W2 W1 L1 L2 L3] of a 6-channel value head
MONEY_UTILITIES = (3.0, 2.0, 1.0, -1.0, -2.0, -3.0)      # cubeless money: gammons 2, backgammons 3
ONE_POINT_UTILITIES = (1.0, 1.0, 1.0, -1.0, -1.0, -1.0)  # 1-point match: every win counts the same


def reward_transform(rewards_current):
    """Game rewards (+-1/2/3 points) -> one-hot outcome channels [W3 W2 W1 L1 L2 L3]
    (all zeros for a reward of 0)."""
    rewards_current = jnp.round(rewards_current)
    term_ch0 = jnp.where(rewards_current == 3, 1.0, 0.0)
    term_ch1 = jnp.where(rewards_current == 2, 1.0, 0.0)
    term_ch2 = jnp.where(rewards_current == 1, 1.0, 0.0)
    term_ch3 = jnp.where(rewards_current == -1, 1.0, 0.0)
    term_ch4 = jnp.where(rewards_current == -2, 1.0, 0.0)
    term_ch5 = jnp.where(rewards_current == -3, 1.0, 0.0)
    return jnp.stack([term_ch0, term_ch1, term_ch2, term_ch3, term_ch4, term_ch5], axis=-1)


# possible things to try: Regret Matching


@dataclass
class NNConfig:
    model_params: Array
    model_state: Array
    should_broadcast: ClassVar[bool] = False
    micro_batch_size: Optional[int] = field(pytree_node=False, default=None)


class AZNetEvaluator(core.Evaluator):
    # neural forward >> compaction overhead: strategies should skip illegal rows
    expensive_evaluation = True

    def __init__(self, forward, value_to_scalar_fn, config=None):
        super().__init__(config)
        self.forward = forward
        self.value_to_scalar_fn = value_to_scalar_fn

    def eval(self, state: pgx.State, idx=None) -> jnp.ndarray:
        (logits, value), _ = self.forward.apply(
            self.config.model_params, self.config.model_state, state.observation, is_eval=True
        )
        return self.value_to_scalar_fn(value)


class Config(BaseModel):
    env_id: pgx.EnvId = "backgammon"
    seed: int = 0
    max_num_iters: int = 400
    max_hours: float = 0.0  # > 0: also stop after this many hours of iterations (wall clock)
    # network params
    num_channels: int = 256   # aka filters
    num_layers: int = 12      # aka residual blocks
    resnet_v2: bool = True
    num_value_channels: int = 1
    # True: the 6-channel value head emits logits of the outcome distribution
    # [W3 W2 W1 L1 L2 L3] (softmax cross-entropy, the opponent's view reverses
    # the channels), so softmax(v) . utilities is the expected equity in points.
    # False (legacy checkpoints): tanh outputs regressed with L2 to signed
    # targets, which compresses the read-out equity ~5-6x.
    value_logits: bool = False
    # utility of each outcome channel, used to pick moves (the value head still
    # learns all six outcomes): MONEY_UTILITIES, ONE_POINT_UTILITIES or any other
    outcome_utilities: Tuple[float, float, float, float, float, float] = MONEY_UTILITIES

    @field_validator("value_logits")
    @classmethod
    def _check_value_logits(cls, v, info):
        if v and info.data.get("num_value_channels") != 6:
            raise ValueError("value_logits requires num_value_channels=6")
        return v
    model_dtype: str = "bfloat16"
    # selfplay params
    selfplay_batch_size: int = 128
    strategy_name: str = "fullturn"   # "two_ply" or "fullturn": move-selection strategy for selfplay and pool generation

    @field_validator("expected_targets")
    @classmethod
    def _check_expected_targets(cls, v, info):
        if v:
            if not info.data.get("value_logits"):
                raise ValueError("expected_targets requires value_logits")
            if v % info.data["training_batch_size"]:
                raise ValueError("expected_targets must be a multiple of training_batch_size")
        return v

    @field_validator("strategy_name")
    @classmethod
    def _check_strategy_name(cls, v):
        if v not in ("two_ply", "fullturn"):
            raise ValueError(f"strategy_name must be 'two_ply' or 'fullturn', got {v!r}")
        return v

    @field_validator("temperature_schedule")
    @classmethod
    def _check_temperature_schedule(cls, v):
        return _validate_temperature_schedule(v, "temperature_schedule")

    @field_validator("sval_temperature_schedule")
    @classmethod
    def _check_sval_temperature_schedule(cls, v):
        return _validate_temperature_schedule(v, "sval_temperature_schedule")

    @field_validator("learning_rate_schedule")
    @classmethod
    def _check_learning_rate_schedule(cls, v):
        if v is None:
            return v
        if not v or v[0][0] != 0:
            raise ValueError(f"learning_rate_schedule must start at step 0, got {v}")
        steps = [s for s, _ in v]
        if any(b <= a for a, b in zip(steps, steps[1:])):
            raise ValueError(f"learning_rate_schedule steps must strictly increase, got {v}")
        if any(lr <= 0 for _, lr in v):
            raise ValueError(f"learning_rate_schedule lrs must be positive, got {v}")
        return v
    temperature: float = 0.1     # when this is zero we take the best move every time, higher values increase randomness
    # per-game temperature mix: [(fraction, temperature), ...], fractions sum to 1.
    # Each game draws its temperature once (fixed for the whole game) - low
    # temperature games give predictable high-quality moves, high temperature
    # games explore lower-equity continuations.  None = use `temperature` for
    # every game.
    temperature_schedule: Optional[List[Tuple[float, float]]] = None
    # LR ladder in OPTIMIZER STEPS [(step, lr), ...], first entry at step 0.
    # Conversion: 1024 optimizer steps = 1 training iteration for the current
    # batch sizes (131072 frames per iteration // 128 training batch).
    # Constant 1e-3 plateaus at parity with 20-iteration-old champions; the
    # ladder descends if a stage also stalls.
    learning_rate_schedule: Optional[List[Tuple[int, float]]] = None
    # strategy sampling temperature for eval/vs_champions (a yardstick, not
    # training data): 0 = argmax
    eval_temperature: float = 0.0
    num_simulations: int = 32    # only active if train_policy_network is True
    max_num_steps: int = 1024
    # training params
    training_batch_size: int = 128
    learning_rate: float = 0.001
    # TD(lambda) between consecutive bootstrap points (every step on the MCTS
    # path, every turn end on the strategy path): 0.0 is pure temporal
    # differencing, 1.0 is pure monte carlo (the game's actual outcome)
    td_lambda: float = 0.9
    # > 0: each iteration trains the value head only on this many sampled
    # turn-end afterstates, with the roll-averaged one-step target (the
    # opponent's greedy reply to every roll) instead of the TD(lambda)
    # target; 0 keeps the TD(lambda) targets on every turn end
    expected_targets: int = 0
    expected_targets_chunk: int = 16  # afterstates per 21-roll expansion
    expected_targets_epochs: int = 1  # passes over the expected-target set per iteration
    # rollout buffer (needs gnubg on PATH): each iteration gnubg grades our
    # strategy's move at rollout_screened fresh decisions from self-play positions;
    # where it reports a loss above rollout_min_gnubg_loss, our move and gnubg's are
    # rolled out by our own network (truncated rollouts, see make_rollout_target_fn)
    # and the averaged outcome distributions become value targets.  gnubg only picks
    # positions and candidate moves; the targets are our own.
    rollout_decisions: int = 0        # decisions rolled out per iteration (0 = off)
    rollout_screened: int = 1024      # decisions graded by gnubg per iteration
    rollout_min_gnubg_loss: float = 0.02
    rollout_screen_plies: int = 2     # gnubg's search depth when grading (0-ply flags are mostly gnubg's own errors)
    rollout_rounds: int = 2           # opponent turn + our reply, then the value head
    rollout_trials: int = 256         # rollouts per candidate move
    rollout_batch: int = 256          # rollouts per jitted chunk
    rollout_mix: float = 0.15         # buffer share of each iteration's training samples
    rollout_max_age: int = 20         # iterations a buffer entry stays in training
    rollout_gnubg_workers: int = 8

    @field_validator("rollout_decisions")
    @classmethod
    def _check_rollout_decisions(cls, v, info):
        if v and not info.data.get("value_logits"):
            raise ValueError("rollout_decisions requires value_logits")
        if v and info.data.get("strategy_name") != "fullturn":
            raise ValueError("rollout_decisions requires the fullturn strategy")
        return v
    # eval params
    eval_interval: int = 1
    load_checkpoint_path: str = ""
    checkpoint_base_path: str = "checkpoints/selfplay"
    # a checkpoint every checkpoint_minutes (and at the end); this run keeps its
    # newest checkpoint_keep_recent and, older than those, the newest of each day
    checkpoint_minutes: float = 60.0
    checkpoint_keep_recent: int = 3
    train_policy_network: bool = True
    values_nodes_at_turn_end: bool = False
    sval_max_steps: int = 100
    sval_custom_max_steps: int = 3
    sval_random_prob: float = 0.5   # fraction of SVAL warmup games acted with uniform-random legal moves instead of strategy moves (off-corridor position diversity)
    # SVAL warmup strategy-move temperature: 0 = greedy argmax.  Per-game schedule
    # works like temperature_schedule (drawn once per game, fixed for the warmup)
    sval_temperature: float = 0.0
    sval_temperature_schedule: Optional[List[Tuple[float, float]]] = None
    num_champions: int = 4
    new_champion_iters: int = 5
    # chunk size for the strategies' skip-path evaluation (chunked_map): small
    # chunks win because only ~10-20% of candidate rows are legal, so big
    # chunks evaluate mostly wasted rows (measured 2026-09-05: c=256 is 2.7x
    # faster than c=8192 at the 128-game selfplay batch)
    micro_batch_size: Optional[int] = 128
    # eval matches run 32 games per champion - even smaller chunks win there
    eval_micro_batch_size: int = 128
    # seed-position pool mix (sums <= 1; the remainder plays the canonical opening).
    # Back games are ~1-2% of positions in games vs gnubg; a few percent of seeds keeps
    # them covered without skewing training towards them.
    seed_backgame_prob: float = 0.025
    seed_blitz_prob: float = 0.025
    seed_race_prob: float = 0.00
    blitz_min_steps: int = 20    # a step is moving one checker and/or re-rolling dice, both players completing a turn usually takes 6 steps
    blitz_max_steps: int = 30
    race_num_moves: int = 150

    model_config = ConfigDict(extra='forbid')


def _validate_temperature_schedule(v, field_name):
    if v is None:
        return v
    if abs(sum(f for f, _ in v) - 1.0) > 1e-6:
        raise ValueError(f"{field_name} fractions must sum to 1, got {v}")
    if any(t < 0 for _, t in v):
        raise ValueError(f"{field_name} temperatures must be >= 0, got {v}")
    return v


def _generate_back_game_board():
    """Random reachable back-game position: black has anchors deep in white's
    home board plus checkers scattered through the outer boards, white holds
    the rest of the board (including its home).  Everything is one uniform
    random composition of 15 checkers per side, so no structure is
    over-represented and no side is ever over-strength."""
    rng = numpy.random
    board = numpy.zeros(ALL_GAME_POSITIONS, dtype=BOARD_DTYPE)

    # black: 1-3 anchors in white's home (points 0-4), the rest of the checkers
    # split uniformly over points 16-22
    num_anchors = int(rng.choice([1, 2, 3]))
    anchor_points = rng.choice(5, size=num_anchors, replace=False)
    for pos in anchor_points:
        board[pos] = int(rng.choice([1, 2, 3]))
    black_anchor_total = int(board[:5].sum())
    front_positions = rng.choice(7, size=PLAYER_CHECKERS - black_anchor_total, replace=True) + 16
    for pos in front_positions:
        board[pos] += 1

    # white: all points not occupied by black anchors are available; pick how
    # many points white holds (4..15), place one checker on each, then spread
    # the rest.  Extra white checkers go on points 5-11, keeping white's deep
    # home board sparse so black's anchors can still be hit out.
    free_points = [p for p in range(BOARD_LENGTH) if board[p] == 0]
    num_white_points = int(rng.choice(range(4, min(len(free_points), PLAYER_CHECKERS) + 1)))
    white_points = rng.choice(free_points, size=num_white_points, replace=False)
    for p in white_points:
        board[p] = -1
    spill_points = [p for p in white_points if p >= 5] or list(white_points)
    white_left = PLAYER_CHECKERS - num_white_points
    while white_left > 0:
        board[int(rng.choice(spill_points))] -= 1
        white_left -= 1

    assert board[BOARD_LENGTH:].sum() == 0  # nothing on bar/off
    assert board.sum() == 0                 # exactly 15 checkers per side
    return board


# per-jit-chunk game count: the fullturn strategy expands each game to up
# to 3060 deduplicated boards, so 8192 games per chunk OOMs the GPU
GEN_BOARDS_BATCH_SIZE = 1024


@lru_cache(maxsize=None)
def _make_run_steps(env, strategy, selection_fn):
    """Jitted game generator, built once per (env, strategy, selection_fn) so
    that each iteration's pool generation reuses the compiled search."""
    batch_size = GEN_BOARDS_BATCH_SIZE
    # scalar handcrafted config: every game shares the same weights, and the
    # strategies handle scalar configs directly (no per-game broadcast needed)
    evaluator_config = SimpleBackgammonEvaluatorConfig()

    @jax.jit
    def run_steps(key, steps):
        init_key, loop_key = jax.random.split(key)
        state = jax.vmap(env.init)(jax.random.split(init_key, batch_size))

        def body_fn(i, carry_state):
            state_carry, k = carry_state
            k_step, k_next = jax.random.split(k)
            chance_logits = state_carry.get_chance_logits()
            is_chance = state_carry.has_chance_logits(chance_logits)

            chance_probs = jax.nn.softmax(chance_logits, axis=-1)
            chance_action = jax.random.categorical(k_step, jnp.log(chance_probs + 1e-8), axis=-1)

            normal_action = strategy.get_next_action_batch(
                state_carry, k_step, evaluator_config, SimpleBackgammonEvaluator
            )

            action = jnp.where(is_chance, chance_action, normal_action)

            step_keys = jax.random.split(k_next, batch_size)
            next_state = jax.vmap(env.step)(state_carry, action, step_keys)
            return next_state, k_next

        final_state, _ = jax.lax.fori_loop(0, steps, body_fn, (state, loop_key))
        mask = jax.vmap(selection_fn)(final_state._board)
        return final_state._board, mask

    return run_steps


def gen_and_select_boards(rng_key, env, strategy, min_steps, max_steps, count, selection_fn):
    run_steps = _make_run_steps(env, strategy, selection_fn)
    collected = []
    while True:
        rng_key, subkey = jax.random.split(rng_key)

        # Sample a single step count for this batch
        steps = int(numpy.random.randint(min_steps, max_steps + 1))

        boards, mask = run_steps(subkey, jnp.int32(steps))

        valid_boards = boards[mask]
        collected_np = jnp.array(valid_boards)
        if jax.process_index() == 0:
            print('    num collected ', collected_np.shape)
        if collected_np.shape[0] > 0:
            collected.append(collected_np)
            total_collected = sum(x.shape[0] for x in collected)
            if total_collected >= count:
                break

    all_collected = jnp.concatenate(collected, axis=0)
    return jnp.array(all_collected[:count], dtype=BOARD_DTYPE)


def _is_blitz_board(board):
    made_points_mask = board[BOARD_LENGTH - HOME_BOARD_LENGTH : BOARD_LENGTH] >= 2
    made_points_count = made_points_mask.sum()
    return made_points_count >= 3


def collect_blitz_boards(rng_key, env, strategy, min_steps, max_steps, count):
    return gen_and_select_boards(rng_key, env, strategy, min_steps, max_steps, count, _is_blitz_board)


def _is_race_board(board):
    no_contact = _is_no_contact(board)
    no_born_off = (board[OFF_IDX] == 0) & (board[OFF_IDX + 1] == 0)

    white_checkers = jnp.where(board[HOME_BOARD_LENGTH:BOARD_LENGTH] < 0, -board[HOME_BOARD_LENGTH:BOARD_LENGTH], 0)
    white_ok = white_checkers.sum() >= 2

    black_checkers = jnp.where(board[0:BOARD_LENGTH - HOME_BOARD_LENGTH] > 0, board[0:BOARD_LENGTH - HOME_BOARD_LENGTH], 0)
    black_ok = black_checkers.sum() >= 2

    return no_contact & no_born_off & white_ok & black_ok


def collect_race_boards(rng_key, env, strategy, num_moves, count):
    return gen_and_select_boards(rng_key, env, strategy, num_moves, num_moves, count, _is_race_board)


def generate_positions_pool(rng_key, env, strategy, config):
    pool_size = config.selfplay_batch_size
    if jax.process_index() == 0:
        print('  generating back games...')
    # 1. Generate back game boards on CPU
    backgame_count = int(pool_size * config.seed_backgame_prob)
    backgame_boards = [ _generate_back_game_board() for _ in range(backgame_count) ]
    backgame_boards = jnp.array(backgame_boards) if backgame_count > 0 else jnp.zeros((0, ALL_GAME_POSITIONS), dtype=BOARD_DTYPE)

    if jax.process_index() == 0:
        print('  generating blitz games...')
    # 2. Generate blitz boards
    blitz_rng_key, race_rng_key = jax.random.split(rng_key)
    blitz_count = int(pool_size * config.seed_blitz_prob)
    blitz_boards = collect_blitz_boards(
        blitz_rng_key, env, strategy, config.blitz_min_steps, config.blitz_max_steps, blitz_count
    ) if blitz_count > 0 else jnp.zeros((0, ALL_GAME_POSITIONS), dtype=BOARD_DTYPE)

    if jax.process_index() == 0:
        print('  generating race games...')
    # 3. Generate race boards
    race_count = int(pool_size * config.seed_race_prob)
    race_boards = collect_race_boards(
        race_rng_key, env, strategy, config.race_num_moves, race_count
    ) if race_count > 0 else jnp.zeros((0, ALL_GAME_POSITIONS), dtype=BOARD_DTYPE)

    if jax.process_index() == 0:
        print('  generating normal games...')
    # 4. Generate normal start boards
    normal_count = pool_size - len(backgame_boards) - len(blitz_boards) - len(race_boards)
    normal_board = jnp.array(START_POSITIONS, dtype=BOARD_DTYPE)
    normal_boards = jnp.tile(normal_board, (normal_count, 1))

    # Combine all
    starting_boards = numpy.concatenate([backgame_boards, blitz_boards, race_boards, normal_boards], axis=0)
    numpy.random.shuffle(starting_boards)

    return jax.device_put(jnp.array(starting_boards))


def make_recurrent_fn(value_to_scalar_fn, forward, env, config):
    def recurrent_fn(model_config, rng_key: jnp.ndarray, action: jnp.ndarray, state: pgx.State):
        # model_config: NNConfig
        # state: embedding
        model_params = model_config.model_params
        model_state = model_config.model_state

        previous_player = state.current_player
        # backgammon requires a PRNGKey per game even though dice rolls are
        # chance actions; the env dynamics themselves are deterministic
        step_keys = jax.random.split(rng_key, state.observation.shape[0])
        state = jax.vmap(env.step)(state, action, step_keys)
        current_player = state.current_player

        (logits, value), _ = forward.apply(model_params, model_state, state.observation, is_eval=True)
        if logits is None:
            logits = jnp.zeros((state.observation.shape[0], env.num_actions), dtype=jnp.float32)
        value = value_to_scalar_fn(value)

        # mask invalid actions
        logits = logits - jnp.max(logits, axis=-1, keepdims=True)
        logits = jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)
        logits = state.get_normal_or_chance_logits_recalc(logits)

        discount = jnp.where(previous_player == current_player, 1.0, -1.0) * jnp.ones_like(value)
        discount = jnp.where(state.terminated, 0.0, discount)
        rewards = state.rewards[jnp.arange(state.rewards.shape[0]), previous_player]
        rewards = reward_transform(rewards) @ jnp.array(config.outcome_utilities, dtype=jnp.float32)
        # NOTE: values_nodes_at_turn_end only selects which nodes the value loss
        # is computed on (see loss_fn); it must never touch the search backup,
        # where a +1 discount is required to propagate values through dice rolls
        # and same-player moves.  Zeroing it here collapsed MCTS node values.
        recurrent_fn_output = mctx.RecurrentFnOutput(
            reward=rewards,
            discount=discount,
            prior_logits=logits,
            value=value,
        )
        return recurrent_fn_output, state
    return recurrent_fn


class SelfplayOutput(NamedTuple):
    # the observation the losses train on: the pre-move state on the MCTS path,
    # the afterstate (board after the move, mover's perspective) on the
    # strategy path, where afterstates are what the strategy scores
    obs: jnp.ndarray
    reward: jnp.ndarray
    terminated: jnp.ndarray
    action_weights: jnp.ndarray
    discount: jnp.ndarray
    is_chance_node: jnp.ndarray
    value: jnp.ndarray  # raw value head output at obs
    is_turn_end: jnp.ndarray
    board: jnp.ndarray  # board behind obs, mover's perspective


def _afterstate_board(state, action):
    """Board after `action` from the mover's perspective, before the turn-change
    flip: exactly the board the lookahead strategy scores for that move.  Rolls
    and passes leave the board unchanged."""
    is_move = (action < ACTION_MOVE_LENGTH) & ~_action_is_noop(action)
    moved = jax.vmap(_move)(state._board, action)
    return jnp.where(is_move[:, jnp.newaxis], moved, state._board)


def strategy_action_and_weights(state, key, strategy, config, eval_cls, temperature):
    """
    Sample actions and policy weights for a batch of states using a backgammon
    lookahead strategy.  Also returns each game's search value: the strategy's
    deepest equity estimate at this node (max over candidate equities, 0 at
    chance or must-pass nodes).

    Chance nodes (start of a turn, dice not yet rolled) are sampled from the
    chance logits so rolls follow the true dice probabilities.  At no-move
    nodes every candidate equity is masked to finfo.min, which overflows to
    -inf after the temperature division, so the softmax would be NaN: fall
    back to the strategy's best action (the NOOP pass) there and zero their
    policy weights.  At partially-legal nodes the masked candidates stay at
    -inf and get zero sampling probability.
    """
    best_action, candidate_equities, candidate_action_indices = \
        strategy.get_next_action_and_equities_batch(state, key, config, eval_cls)
    key_move, key_dice = jax.random.split(key)

    chance_logits = state.get_chance_logits()
    is_chance = state.has_chance_logits(chance_logits)
    dice_action = jax.random.categorical(key_dice, chance_logits, axis=-1)

    B = state.observation.shape[0]
    temperature = jnp.asarray(temperature) * jnp.ones((B,))  # scalar or per-game (B,)
    # illegal candidates carry the finfo.min marker (finite, so it must be
    # tested explicitly before the temperature division)
    legal = candidate_equities > jnp.finfo(jnp.float32).min / 2
    logits = jnp.where(
        legal, candidate_equities / jnp.maximum(temperature, 1e-6)[:, jnp.newaxis], -jnp.inf)
    has_candidates = legal.any(axis=-1)
    game_range = jnp.arange(state.observation.shape[0])

    idx = jax.random.categorical(key_move, logits, axis=-1)
    move_action = candidate_action_indices[game_range, idx]
    move_action = jnp.where(has_candidates, move_action, best_action)
    action = jnp.where(is_chance, dice_action, move_action)

    probs = jax.nn.softmax(logits, axis=-1)
    probs = jnp.where(has_candidates[:, jnp.newaxis], probs, 0.0)
    action_weights = jnp.zeros((state.observation.shape[0], ACTION_TOTAL_LENGTH), dtype=jnp.float32)
    # scatter-max: candidate_action_indices can contain duplicates (doubles and
    # single-die states give die1_idx == die2_idx); .set() would clobber a legal
    # candidate's prob with a later duplicate's 0
    action_weights = action_weights.at[game_range[:, jnp.newaxis], candidate_action_indices].max(probs)

    # the strategy's search value at this node: the deepest equity estimate of
    # the current turn (max over candidates).  Illegal entries carry the
    # finfo.min mask marker; an all-masked node (must-pass) has no candidates
    # and chance nodes carry meaningless candidate boards - both report 0.
    max_eq = jnp.max(candidate_equities, axis=-1)
    search_value = jnp.where(
        is_chance | (max_eq <= jnp.finfo(jnp.float32).min / 2), 0.0, max_eq
    )
    return action, action_weights, is_chance, search_value


def make_selfplay_fn(forward, value_to_scalar_fn, env, config, strategy, eval_cls):
    recurrent_fn = make_recurrent_fn(value_to_scalar_fn, forward, env, config)

    @partial(jax.pmap, in_axes=(0, 0, None))
    def selfplay(model_config: NNConfig, rng_key: jnp.ndarray, pool_of_start_boards: jnp.ndarray) -> SelfplayOutput:
        batch_size = config.selfplay_batch_size // jax.device_count()

        def custom_init_fn(key):
            key1, key2 = jax.random.split(key)
            state = env._init(key1)

            idx = jax.random.randint(key2, shape=(), minval=0, maxval=pool_of_start_boards.shape[0])
            selected_board = pool_of_start_boards[idx]

            legal_action_mask = _arr_legal_action_mask(selected_board, state._playable_dice)

            state = state.replace(
                _board=selected_board,
                legal_action_mask=legal_action_mask
            )

            obs = env.observe(state)
            return state.replace(observation=obs)

        def step_fn(state, key) -> SelfplayOutput:
            key1, key2 = jax.random.split(key)
            observation = state.observation

            chance_logits = state.get_chance_logits()
            is_chance_node = state.has_chance_logits(chance_logits)
            if config.train_policy_network:
                (logits, value), _ = forward.apply(
                    model_config.model_params, model_config.model_state, observation, is_eval=True
                )
                if logits is None:
                    logits = jnp.zeros((observation.shape[0], env.num_actions), dtype=jnp.float32)
                value_scalar = value_to_scalar_fn(value)
                # if chance logits are available (meaning upcoming action is stochastic) use those instead
                logits = state.get_normal_or_chance_logits(logits, chance_logits)

                root = mctx.RootFnOutput(prior_logits=logits, value=value_scalar, embedding=state)

                policy_output = mctx.gumbel_muzero_policy(
                    params=model_config,
                    rng_key=key1,
                    root=root,
                    recurrent_fn=recurrent_fn,
                    num_simulations=config.num_simulations,
                    invalid_actions=~state.legal_action_mask,
                    qtransform=mctx.qtransform_completed_by_mix_value,
                    gumbel_scale=1.0,
                )
                action = policy_output.action
                action_weights = policy_output.action_weights
                board = state._board
            else:
                action, action_weights, is_chance_node, _ = strategy_action_and_weights(
                    state, key1, strategy, model_config, eval_cls, game_temperatures
                )
                board = _afterstate_board(state, action)
                observation = jax.vmap(_make_observation)(board)
                (_, value), _ = forward.apply(
                    model_config.model_params, model_config.model_state, observation, is_eval=True
                )

            actor = state.current_player
            keys = jax.random.split(key2, batch_size)
            previous_player = state.current_player
            state = jax.vmap(auto_reset(env.step, custom_init_fn))(state, action, keys)
            discount = jnp.where(previous_player == state.current_player, 1.0, -1.0) * jnp.ones((batch_size,))
            discount = jnp.where(state.terminated, 0.0, discount)

            is_turn_end = (previous_player != state.current_player) | state.terminated

            return state, SelfplayOutput(
                obs=observation,
                action_weights=action_weights,
                reward=state.rewards[jnp.arange(state.rewards.shape[0]), actor],
                terminated=state.terminated,
                discount=discount,
                is_chance_node=is_chance_node,
                value=value,
                is_turn_end=is_turn_end,
                board=board,
            )

        rng_key, sub_key = jax.random.split(rng_key)
        keys = jax.random.split(sub_key, batch_size)
        state = jax.vmap(custom_init_fn)(keys)

        # per-game temperature: each game draws its temperature once from the
        # schedule (or uses the scalar `temperature` when no schedule is set)
        # and keeps it for the whole game, so low-temperature games stay
        # consistent and high-temperature games genuinely explore
        if config.temperature_schedule is not None:
            fractions = jnp.array([f for f, _ in config.temperature_schedule])
            temps = jnp.array([t for _, t in config.temperature_schedule])
            key_temp, rng_key = jax.random.split(rng_key)
            schedule_idx = jax.random.categorical(key_temp, jnp.log(fractions), axis=-1, shape=(batch_size,))
            game_temperatures = jnp.array([t for _, t in config.temperature_schedule])[schedule_idx]
        else:
            game_temperatures = config.temperature

        # per-game SVAL warmup temperature: drawn once per game (like the
        # collection temperature) so warmup corridors vary between greedy
        # (t=0), near-greedy and exploratory - on top of the random-move
        # games chosen by sval_random_prob
        if config.sval_temperature_schedule is not None:
            sval_fractions = jnp.array([f for f, _ in config.sval_temperature_schedule])
            key_temp, rng_key = jax.random.split(rng_key)
            sval_idx = jax.random.categorical(key_temp, jnp.log(sval_fractions), axis=-1, shape=(batch_size,))
            sval_game_temperatures = jnp.array([t for _, t in config.sval_temperature_schedule])[sval_idx]
        else:
            sval_game_temperatures = config.sval_temperature

        # this is a simplified version of Apply Self-Supervised Value Alignment (SVAL)
        # where we warmup all games within the batch by a number of randomly chosen steps based on position type
        max_warmup_steps = max(config.sval_max_steps, config.sval_custom_max_steps)
        if max_warmup_steps > 0:
            rng_key, sval_key = jax.random.split(rng_key)
            is_initial = (state._board == jnp.array(START_POSITIONS)).all(axis=-1)

            # Sample step limits for standard initial boards vs custom created boards
            random_steps_initial = jax.random.randint(sval_key, (batch_size,), 0, config.sval_max_steps + 1)
            random_steps_custom = jax.random.randint(sval_key, (batch_size,), 0, config.sval_custom_max_steps + 1)
            limit_steps = jnp.where(is_initial, random_steps_initial, random_steps_custom)

            # a per-game coin flip (fixed for the whole warmup) decides whether
            # the game is warmed up with random legal moves instead of greedy
            # strategy play: purely greedy warmups keep every collected state
            # on a greedy corridor, random play seeds the off-corridor
            # positions the value net must also judge (and punish)
            key_mask, rng_key = jax.random.split(rng_key)
            is_random_game = jax.random.uniform(key_mask, (batch_size,)) < config.sval_random_prob

            def sval_body(i, carry):
                state_carry, key_carry = carry
                key_act, key_rand, key_reset, key_next = jax.random.split(key_carry, 4)

                # strategy moves at the game's warmup temperature (0 = argmax);
                # chance nodes roll from the true dice odds inside
                strategy_action, _, _, _ = strategy_action_and_weights(
                    state_carry, key_act, strategy, model_config, eval_cls, sval_game_temperatures
                )

                # random: uniform over legal moves; at chance nodes the roll
                # is sampled from the true dice odds
                key_move, key_dice = jax.random.split(key_rand)
                move_logits = jnp.where(
                    state_carry.legal_action_mask, 0.0, jnp.float32(-jnp.inf)
                )
                random_move = jax.random.categorical(key_move, move_logits, axis=-1)
                chance_logits = state_carry.get_chance_logits()
                random_dice = jax.random.categorical(key_dice, chance_logits, axis=-1)
                random_action = jnp.where(
                    state_carry.has_chance_logits(chance_logits), random_dice, random_move
                )

                action = jnp.where(is_random_game, random_action, strategy_action)

                next_state = jax.vmap(auto_reset(env.step, custom_init_fn))(
                    state_carry, action, jax.random.split(key_reset, batch_size)
                )

                # Conditionally step only if the game has not reached its specific warmup steps limit
                should_step = i < limit_steps
                state_next = jax.vmap(
                    lambda step, a, b: jax.tree_util.tree_map(lambda x, y: jnp.where(step, x, y), a, b)
                )(should_step, next_state, state_carry)
                return state_next, key_next

            state, rng_key = jax.lax.fori_loop(0, max_warmup_steps, sval_body, (state, rng_key))

        key_seq = jax.random.split(rng_key, config.max_num_steps)
        _, data = jax.lax.scan(step_fn, state, key_seq)

        return data
    return selfplay


class Sample(NamedTuple):
    obs: jnp.ndarray
    policy_tgt: jnp.ndarray
    value_tgt: jnp.ndarray
    mask: jnp.ndarray
    is_chance_node: jnp.ndarray
    is_turn_end: jnp.ndarray
    board: jnp.ndarray
    terminated: jnp.ndarray


def make_compute_loss_input_fn(reward_transform_fn, config):
    lam = config.td_lambda

    def to_mover(x, discount):
        """Carry a value from the next step's mover to this step's mover:
        discount is +1 (same player), -1 (turn change) or 0 (terminal)."""
        if config.value_logits:
            # outcome distribution: the opponent's view reverses the channels
            flipped = jnp.where((discount < 0)[..., jnp.newaxis], x[..., ::-1], x)
            return flipped * jnp.abs(discount)[..., jnp.newaxis]
        return x * discount[..., jnp.newaxis]

    @jax.pmap
    def compute_loss_input(data: SelfplayOutput) -> Sample:
        batch_size = config.selfplay_batch_size // jax.device_count()
        # If episode is truncated, there is no value target
        # So when we compute value loss, we need to mask it
        value_mask = jnp.cumsum(data.terminated[::-1, :], axis=0)[::-1, :] >= 1

        rewards_transformed = jax.vmap(reward_transform_fn)(data.reward)
        predictions = data.value.astype(jnp.float32)
        if config.value_logits:
            predictions = jax.nn.softmax(predictions, axis=-1)
        # bootstrap points: every step on the MCTS path (state values), turn
        # ends on the strategy path (afterstate values: the board the mover
        # leaves for the opponent)
        if config.train_policy_network:
            is_point = jnp.ones_like(data.terminated)
        else:
            is_point = data.is_turn_end
            # the afterstate of a winning move is the final board: its value is
            # the outcome itself
            predictions = jnp.where(data.terminated[..., jnp.newaxis], rewards_transformed, predictions)

        def body_fn(carry, ix):
            # carry: lambda-return and prediction of the next bootstrap point,
            # from the perspective of the mover at step ix + 1
            ret, pred = (to_mover(x, data.discount[ix]) for x in carry)
            point = is_point[ix][..., jnp.newaxis]
            ret = jnp.where(point, (1.0 - lam) * pred + lam * ret, ret) + rewards_transformed[ix]
            pred = jnp.where(point, predictions[ix], pred)
            return (ret, pred), ret

        zeros = jnp.zeros((batch_size, config.num_value_channels))
        _, value_tgt = jax.lax.scan(body_fn, (zeros, zeros), jnp.arange(config.max_num_steps)[::-1])
        value_tgt = value_tgt[::-1]

        masked_weights = jnp.where(data.is_chance_node[..., jnp.newaxis], 0.0, data.action_weights)

        return Sample(
            obs=data.obs,
            policy_tgt=masked_weights,
            value_tgt=value_tgt,
            mask=value_mask,
            is_chance_node=data.is_chance_node,
            is_turn_end=data.is_turn_end,
            board=data.board,
            terminated=data.terminated,
        )
    return compute_loss_input


def make_expected_target_fn(forward, env, config, strategy, eval_cls, reward_transform_fn):
    """21-roll averaged one-step value targets for afterstates.

    For an afterstate (mover's perspective, turn not yet passed) the opponent
    rolls each of the 21 distinct rolls and replies with the strategy's best
    full move; the target is the probability-weighted mean of the mover's
    outcome distribution after each reply: the opponent's afterstate value
    with its channels reversed, or the outcome when the reply bears off the
    last checker."""
    assert hasattr(strategy, "full_turn_details"), "expected targets need the full-turn strategy"
    roll_p = jnp.exp(DICE_ROLL_LOGITS)  # probability of each of the 21 distinct rolls
    chunk = config.expected_targets_chunk
    n_states = chunk * NUM_DICE_PAIRS

    def expand(model_config, boards, key):  # (chunk, 28) -> (chunk, 6)
        state = jax.vmap(env.init)(jax.random.split(key, chunk))
        state = jax.vmap(_change_turn)(state.replace(_board=boards), jax.random.split(key, chunk))
        state = jax.tree_util.tree_map(lambda x: jnp.repeat(x, NUM_DICE_PAIRS, axis=0), state)
        rolls = jnp.tile(jnp.arange(NUM_DICE_PAIRS), chunk) + ACTION_MOVE_LENGTH
        state = jax.vmap(env.step)(state, rolls, jax.random.split(key, n_states))
        reply = strategy.full_turn_details(state, model_config, eval_cls).best_board  # opponent's view
        (_, v), _ = forward.apply(model_config.model_params, model_config.model_state,
                                  jax.vmap(_make_observation)(reply), is_eval=True)
        value = jax.nn.softmax(v.astype(jnp.float32), axis=-1)
        won = reward_transform_fn(jax.vmap(_calc_win_score)(reply)).astype(jnp.float32)
        value = jnp.where((reply[:, OFF_IDX] == PLAYER_CHECKERS)[:, jnp.newaxis], won, value)
        return jnp.einsum("r,crk->ck", roll_p, value[:, ::-1].reshape(chunk, NUM_DICE_PAIRS, -1))  # mover's view

    @jax.jit
    def expected_targets(model_config, boards, key):  # (n * chunk, 28) -> (n * chunk, 6)
        boards = boards.reshape(-1, chunk, boards.shape[-1])
        keys = jax.random.split(key, boards.shape[0])
        return jax.lax.map(lambda a: expand(model_config, *a), (boards, keys)).reshape(-1, config.num_value_channels)

    return expected_targets


def make_rollout_target_fn(forward, env, config, strategy, eval_cls):
    """Truncated rollouts of afterstates with our own network.

    Each afterstate (mover's perspective, opponent to roll) is played on for
    config.rollout_rounds rounds (an opponent turn and the mover's reply), both
    sides playing the strategy's best full move, and the board after the last
    reply is scored by the value head; a game that ends earlier scores its
    outcome.  Returns the mover's outcome distribution [W3 .. L3] per rollout.
    The roll of turn t comes from fold_in(game_key, t), so rollouts that share
    a game key share their dice."""
    assert hasattr(strategy, "full_turn_details"), "rollout targets need the full-turn strategy"
    turns = config.rollout_rounds * env.num_players
    batch = config.rollout_batch

    def roll_out(model_config, boards, game_keys):  # (batch, 28), (batch, key) -> (batch, 6)
        def turn(t, carry):
            board, done, outcome = carry  # board: the last mover's afterstate, its own view
            state = jax.vmap(env.init)(game_keys)
            state = jax.vmap(_change_turn)(state.replace(_board=board), game_keys)
            keys = jax.vmap(jax.random.fold_in)(game_keys, jnp.full(batch, t))
            roll = jax.vmap(lambda k: jax.random.categorical(k, DICE_ROLL_LOGITS))(keys) + ACTION_MOVE_LENGTH
            state = jax.vmap(env.step)(state, roll, game_keys)
            reply = strategy.full_turn_details(state, model_config, eval_cls).best_board  # replier's view
            won = reward_transform(jax.vmap(_calc_win_score)(reply)).astype(jnp.float32)
            won = jnp.where(t % env.num_players == 0, won[:, ::-1], won)  # even turns are the opponent's
            finished = ~done & (reply[:, OFF_IDX] == PLAYER_CHECKERS)
            outcome = jnp.where(finished[:, jnp.newaxis], won, outcome)
            return jnp.where(done[:, jnp.newaxis], board, reply), done | finished, outcome

        init = (boards, jnp.zeros(batch, dtype=jnp.bool_), jnp.zeros((batch, config.num_value_channels)))
        board, done, outcome = jax.lax.fori_loop(0, turns, turn, init)
        # after an even number of turns the board is the mover's afterstate again
        (_, v), _ = forward.apply(model_config.model_params, model_config.model_state,
                                  jax.vmap(_make_observation)(board), is_eval=True)
        return jnp.where(done[:, jnp.newaxis], outcome, jax.nn.softmax(v.astype(jnp.float32), axis=-1))

    @jax.jit
    def rollout_targets(model_config, boards, game_keys):  # (n * batch, 28), (n * batch, key)
        boards = boards.reshape(-1, batch, boards.shape[-1])
        game_keys = game_keys.reshape(-1, batch, *game_keys.shape[1:])
        return jax.lax.map(lambda a: roll_out(model_config, *a), (boards, game_keys)).reshape(
            -1, config.num_value_channels)

    return rollout_targets


def make_decision_fn(env, config, strategy, eval_cls):
    """Afterstates (mover's view) -> the opponent's next decision: the board it
    moves from (its own view) after a fresh roll, the dice, and the strategy's
    best full move."""
    batch = config.rollout_batch

    def decide(model_config, boards, key):
        keys = jax.random.split(key, batch)
        state = jax.vmap(env.init)(keys)
        state = jax.vmap(_change_turn)(state.replace(_board=boards), keys)
        roll = jax.random.categorical(key, DICE_ROLL_LOGITS, shape=(batch,)) + ACTION_MOVE_LENGTH
        state = jax.vmap(env.step)(state, roll, keys)
        best = strategy.full_turn_details(state, model_config, eval_cls).best_board
        return state._board, state._dice, best

    @jax.jit
    def decisions(model_config, boards, key):  # (n * batch, 28)
        boards = boards.reshape(-1, batch, boards.shape[-1])
        keys = jax.random.split(key, boards.shape[0])
        out = jax.lax.map(lambda a: decide(model_config, *a), (boards, keys))
        return jax.tree_util.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), out)

    return decisions


class RolloutBuffer:
    """Afterstates with rollout value targets, each kept for max_age iterations."""

    def __init__(self, max_age):
        self.max_age = max_age
        self.boards = numpy.zeros((0, ALL_GAME_POSITIONS), dtype=BOARD_DTYPE)
        self.targets = numpy.zeros((0, len(MONEY_UTILITIES)), dtype=numpy.float32)
        self.iteration = numpy.zeros(0, dtype=numpy.int32)

    def add(self, boards, targets, iteration):
        keep = self.iteration > iteration - self.max_age
        self.boards = numpy.concatenate([self.boards[keep], boards.astype(BOARD_DTYPE)])
        self.targets = numpy.concatenate([self.targets[keep], targets.astype(numpy.float32)])
        self.iteration = numpy.concatenate([self.iteration[keep], numpy.full(len(boards), iteration, numpy.int32)])

    def __len__(self):
        return len(self.boards)

    def samples(self, n, key, like: "Sample") -> "Sample":
        """n buffer entries as value-only training samples shaped like `like`'s rows."""
        pick = numpy.asarray(jax.random.choice(key, len(self), (n,), replace=len(self) < n))
        boards = self.boards[pick]
        obs = numpy.asarray(jax.vmap(_make_observation)(jnp.asarray(boards)))
        return Sample(
            obs=obs.astype(like.obs.dtype),
            policy_tgt=numpy.zeros((n, *like.policy_tgt.shape[1:]), like.policy_tgt.dtype),
            value_tgt=self.targets[pick].astype(like.value_tgt.dtype),
            mask=numpy.ones(n, like.mask.dtype),
            is_chance_node=numpy.zeros(n, like.is_chance_node.dtype),
            is_turn_end=numpy.ones(n, like.is_turn_end.dtype),
            board=boards.astype(like.board.dtype),
            terminated=numpy.zeros(n, like.terminated.dtype),
        )


def gnubg_scoring(utilities):
    """gnubg's scoring that matches our outcome utilities."""
    scorings = {tuple(MONEY_UTILITIES): "money", tuple(ONE_POINT_UTILITIES): "1point"}
    if tuple(utilities) not in scorings:
        raise ValueError(f"no gnubg scoring matches outcome_utilities {utilities}")
    return scorings[tuple(utilities)]


def rollout_buffer_step(samples, model_config, key, iteration, buffer, decisions_fn, rollout_fn, pool, config):
    """Screen fresh decisions from this iteration's self-play with gnubg, roll out
    our move and gnubg's at the flagged ones, add the targets to the buffer.
    Returns log entries."""
    from examples.gnubg.gnubg_match import Request, to_gnubg, from_gnubg, apply_gnubg_move, DIE_OFFSET

    pick_key, decide_key, choose_key, dice_key = jax.random.split(key, 4)
    eligible = numpy.flatnonzero(samples.is_turn_end & samples.mask & ~samples.is_chance_node & ~samples.terminated)
    n = config.rollout_screened
    pick = numpy.asarray(jax.random.choice(pick_key, eligible, (n,), replace=eligible.size < n))
    before, dice, ours = (numpy.asarray(x) for x in decisions_fn(model_config, jnp.asarray(samples.board[pick]), decide_key))
    moved = (ours != before).any(axis=1)
    idx = numpy.flatnonzero(moved)
    grades = pool.grade([Request(config.rollout_screen_plies, *(dice[i] + DIE_OFFSET), to_gnubg(before[i]), to_gnubg(ours[i])) for i in idx])
    loss = numpy.array([vb - vo for _, vb, vo, _ in grades])
    flagged = idx[loss > config.rollout_min_gnubg_loss]
    log = {"rollout/screened": int(moved.sum()), "rollout/flagged": int(flagged.size),
           "rollout/screen_gnubg_loss": float(loss.mean()) if loss.size else 0.0}
    if not flagged.size:
        return log
    chosen = numpy.asarray(jax.random.choice(
        choose_key, flagged, (min(config.rollout_decisions, flagged.size),), replace=False))
    move_of = dict(zip(idx, (g[3] for g in grades)))
    theirs = numpy.stack([from_gnubg(apply_gnubg_move(to_gnubg(before[i]), move_of[i])) for i in chosen])
    candidates = numpy.concatenate([ours[chosen], theirs])  # (2D, 28): ours, then gnubg's
    # every candidate gets rollout_trials rollouts; trial t of a decision has the same dice for both moves
    D, T = len(chosen), config.rollout_trials
    deal_keys = jax.random.split(dice_key, D * T).reshape(D, T, -1)
    boards = numpy.repeat(candidates, T, axis=0)
    keys = jnp.concatenate([deal_keys, deal_keys]).reshape(2 * D * T, -1)
    pad = (-len(boards)) % config.rollout_batch
    boards = numpy.concatenate([boards, numpy.repeat(boards[:1], pad, axis=0)])
    keys = jnp.concatenate([keys, jnp.repeat(keys[:1], pad, axis=0)])
    outcomes = numpy.asarray(rollout_fn(model_config, jnp.asarray(boards), keys))[:2 * D * T]
    targets = outcomes.reshape(2 * D, T, -1).mean(axis=1)
    buffer.add(candidates, targets, iteration)
    equity = targets @ numpy.asarray(config.outcome_utilities, dtype=numpy.float32)
    flagged_loss = dict(zip(idx, loss))
    log.update({"rollout/decisions": D, "rollout/buffer_size": len(buffer),
                "rollout/gnubg_loss": float(numpy.mean([flagged_loss[i] for i in chosen])),
                "rollout/diff": float((equity[D:] - equity[:D]).mean())})  # gnubg's move minus ours
    return log


def make_loss_fn(forward, value_to_scalar_fn, env, config):
    def loss_fn(model_params, model_state, samples: Sample):
        (logits, value), model_state = forward.apply(
            model_params, model_state, samples.obs, is_eval=False
        )

        if config.train_policy_network:
            policy_loss = optax.softmax_cross_entropy(logits, samples.policy_tgt)
            policy_loss = jnp.where(samples.is_chance_node, 0.0, policy_loss)  # do not count chance nodes in policy loss
            if config.values_nodes_at_turn_end:
                policy_loss = jnp.where(samples.is_turn_end, policy_loss, 0.0)
            policy_loss = jnp.mean(policy_loss)
        else:
            policy_loss = jnp.float32(0.0)

        if config.value_logits:
            value_loss = optax.softmax_cross_entropy(value.astype(jnp.float32), samples.value_tgt)
        else:
            value_loss = optax.l2_loss(value, samples.value_tgt).mean(axis=-1)
        v_mask = samples.mask
        v_mask = jnp.where(samples.is_chance_node, 0.0, v_mask)  # do not count chance nodes in value loss
        if config.values_nodes_at_turn_end:
            v_mask = jnp.where(samples.is_turn_end, v_mask, 0.0)
        value_loss = jnp.mean(value_loss * v_mask)

        return policy_loss + value_loss, (model_state, policy_loss, value_loss)
    return loss_fn


def make_train_fn(optimizer, loss_fn):
    @partial(jax.pmap, axis_name="i")
    def train(model, opt_state, data: Sample):
        model_params, model_state = model
        grads, (model_state, policy_loss, value_loss) = jax.grad(loss_fn, has_aux=True)(
            model_params, model_state, data
        )
        grads = jax.lax.pmean(grads, axis_name="i")
        updates, opt_state = optimizer.update(grads, opt_state)
        model_params = optax.apply_updates(model_params, updates)
        model = (model_params, model_state)
        return model, opt_state, policy_loss, value_loss
    return train


def _sample_action_with_dice(state, key, logits):
    """Sample an action from legal-masked `logits`, but at chance nodes sample
    the dice roll from the chance logits so rolls follow the true 1/36, 2/36
    dice probabilities instead of the network's distribution over the 21 pairs."""
    key_move, key_dice, key_next = jax.random.split(key, 3)
    move_action = jax.random.categorical(key_move, logits, axis=-1)
    chance_logits = state.get_chance_logits()
    is_chance = state.has_chance_logits(chance_logits)
    dice_action = jax.random.categorical(key_dice, chance_logits, axis=-1)
    return jnp.where(is_chance, dice_action, move_action), key_next



def duplicate_dice(state, action, game_keys, rolls):
    """Duplicate dice for evaluation: at chance nodes replace `action` with a
    roll drawn from fold_in(game key, rolls so far), so games that share a key
    get the same dice sequence whatever moves are played.  Returns the actions
    and the updated per-game roll counts."""
    is_chance = state.has_chance_logits_recalc()
    keys = jax.vmap(jax.random.fold_in)(game_keys, rolls)
    roll = jax.vmap(lambda k: jax.random.categorical(k, DICE_ROLL_LOGITS))(keys) + ACTION_MOVE_LENGTH
    return jnp.where(is_chance, roll, action), rolls + is_chance


def make_evaluate_fn(forward, value_to_scalar_fn, env, config, strategy, eval_cls):
    """Play current-model vs champion-pool matches with the deployment player:
    the full-turn lookahead strategy driven by each side's own value head, at
    config.eval_temperature (0 = argmax).

    Each of the k champions gets its own sub-match of games_per_champ games,
    run sequentially via lax.scan (one compiled while_loop, executed k times;
    vmapping the strategy internals explodes the compile).  All sub-matches
    share starting boards and dice sequences, so per-champion win rates are a
    paired comparison.  Within a sub-match games are duplicate: each deal (a
    starting key and its dice sequence, see duplicate_dice) is played once
    with the current model in each seat, cancelling most of the dice luck.
    At every step both sides' moves are computed with
    strategy_action_and_weights and selected per game by whose turn it is;
    the unused call is discarded, costing 2x strategy work but keeping the
    compiled graph static.

    Returns per-game rewards of the current model, laid out champion-major
    (k * games_per_champ) per device."""

    @jax.pmap
    def evaluate(champions, rng_key, model_config: NNConfig):
        champs_params, champs_states = champions
        k = jax.tree_util.tree_leaves(champs_params)[0].shape[0]
        batch_size = config.selfplay_batch_size // jax.device_count()
        games_per_champ = batch_size // k
        temperature = jnp.asarray(config.eval_temperature)
        # the eval's matches are 32-game batches: a smaller skip-path chunk
        # than selfplay's is measurably faster there
        my_cfg = NNConfig(
            model_params=model_config.model_params,
            model_state=model_config.model_state,
            micro_batch_size=config.eval_micro_batch_size,
        )

        assert games_per_champ % env.num_players == 0, "duplicate games need one game per seat"
        num_deals = games_per_champ // env.num_players
        key, subkey = jax.random.split(rng_key)
        # shared across champions: every sub-match faces identical boards+dice;
        # each deal is played once per seat of the current model
        deal_keys = jax.random.split(subkey, num_deals)
        game_keys = jnp.concatenate([deal_keys] * env.num_players)
        my_pid = jnp.repeat(jnp.arange(env.num_players), num_deals)
        game_range = jnp.arange(games_per_champ)

        def champ_match(champ_params, champ_state):
            champ_cfg = NNConfig(
                model_params=champ_params,
                model_state=champ_state,
                micro_batch_size=config.eval_micro_batch_size,
            )
            state = jax.vmap(env.init)(game_keys)
            R = jnp.zeros(games_per_champ)
            terminated = jnp.zeros(games_per_champ, dtype=jnp.bool_)

            def cond(carry):
                # step cap: a game that drags past max_num_steps counts as a
                # draw (R stays 0) instead of hanging the training loop
                return (~carry[1].terminated.all()) & (carry[4] < config.max_num_steps)

            def body_fn(carry):
                key, state, R, terminated, step_i, rolls = carry
                key, k_step, k_next = jax.random.split(key, 3)
                is_my_turn = state.current_player == my_pid
                my_action, _, _, _ = strategy_action_and_weights(
                    state, k_step, strategy, my_cfg, eval_cls, temperature
                )
                champ_action, _, _, _ = strategy_action_and_weights(
                    state, k_step, strategy, champ_cfg, eval_cls, temperature
                )
                action = jnp.where(is_my_turn, my_action, champ_action)
                action, rolls = duplicate_dice(state, action, game_keys, rolls)
                step_keys = jax.random.split(k_next, games_per_champ)
                state = jax.vmap(env.step)(state, action, step_keys)
                newly = state.terminated & ~terminated
                R = R + state.rewards[game_range, my_pid] * newly
                return key, state, R, state.terminated, step_i + 1, rolls

            _, _, R, _, _, _ = jax.lax.while_loop(
                cond,
                body_fn,
                (subkey, state, R, terminated, jnp.int32(0), jnp.zeros(games_per_champ, dtype=jnp.int32)),
            )
            return R

        R_all = jax.lax.scan(
            lambda _, xs: (None, champ_match(xs[0], xs[1])),
            None, (champs_params, champs_states),
        )[1]
        # champion-major flat layout so the caller's per-champion reshape holds
        return R_all.reshape(k * games_per_champ)
    return evaluate


def main_selfplay():
    config = Config(
        train_policy_network=False,
        values_nodes_at_turn_end=True,
        num_value_channels=6,
        # --- collection temperature schedule history ---------------------
        # (comment out superseded schedules, keep them for reference; note
        # the iteration at which each schedule was first used - iteration 0
        # of the run resumed from weights ..._00028.pkl)
        # 2026-09-05, iter 0: first schedule after the flat-head fix (the old
        #   scalar temperature=0.1 made sampling noise dominate selfplay)
        # temperature_schedule=[(0.40, 0.001), (0.30, 0.01), (0.20, 0.1), (0.10, 0.5)],
        # 2026-12-18, iter 0: temperatures divide the strategy's equities,
        #   which the compressed tanh head reported at ~1/7 scale: measured on
        #   it102, T=0.1 and T=0.5 picked the best move only 43% / 39% of the
        #   time (0.09 / 0.10 equity lost per move), so 30% of games were
        #   near-random.  With value_logits equities are in points; 0.5 is
        #   dropped and 0.1 now costs about what 0.01 did before.
        temperature_schedule=[(0.40, 0.001), (0.40, 0.01), (0.20, 0.1)],
        # warmup corridors: half argmax, quarters at 0.01 / 0.1 (the
        # uniform-random half is separate, via sval_random_prob)
        sval_temperature_schedule=[(0.5, 0.0), (0.25, 0.01), (0.25, 0.1)],
        # --- learning rate schedule history ------------------------------
        # (comment out superseded schedules; note the iteration each was
        # first used - iteration 0 here = resume from the ladder run's
        # ..._15:12:49_00100.pkl, i.e. it232 + 100 ladder iterations)
        # constant 1e-3: original run (it0-28) and this run's iters 0-232 -
        # genuine early improvement, then ~200 iterations at parity with
        # 20-iteration-old champions (plateau)
        # 2026-09-07, iter 0 (resume from it232): ladder 3e-4 -> 1e-4 ->
        #   3e-5 at iterations 40 / 80 (= steps 40960 / 81920).  The ladder
        #   run's it102 vs it233: 0.506 over 761 tournament games - no gain.
        # 2026-09-08, iter 0 (resume from ladder-run it100): continue the
        #   final stage at 3e-5
        # learning_rate_schedule=[(0, 3e-5)],
        # Until 2026-12-19 params and Adam state were bfloat16, which rounds
        # away updates below half an ulp: of the intended update, about 100%
        # was applied at 1e-3, 90% at 3e-4, 13% at 1e-4 and 1% at 3e-5, so
        # the ladder's lower stages barely trained.
        # 2026-12-19, iter 0 (resume from ladder-run it102): float32 master
        #   weights (bfloat16 compute), restart at 3e-4 for the new value head
        # learning_rate_schedule=[(0, 3e-4)],
        # 2026-12-20, it81 of that run: 1e-4 (0.527 vs 3e-4 over 1024 games);
        #   3e-5 was no better than 1e-4 at either it79 or the lambda-0.7 it63
        learning_rate_schedule=[(0, 1e-4)],
        # --- objective history -------------------------------------------
        # td_lambda 0.9 per env step (~0.71 per turn): original runs
        # 2026-09-09, iter 0: td_lambda 1.0 + a search-consistency auxiliary
        #   loss (since removed) - parity with the pre-change it102
        # 2026-12-18, iter 0 (resume from ladder-run it102): the value head is
        #   trained on afterstates (the boards the strategy scores) instead of
        #   the board before the last die, and emits outcome logits
        #   (value_logits) instead of compressed signed tanh values
        # td_lambda=1.0,
        # 2026-12-20, iter 0 (resume from ladder-run it102): td_lambda 0.9.
        #   lambda 1.0 at 3e-4 fell to 0.24 vs it102 within 11 iterations
        #   (the 2026-09 lambda=1 run was nearly frozen by bf16 rounding, so
        #   it never tested lambda=1); lambda 0.9 at 3e-4 gave 0.64.
        # td_lambda=0.9,
        # 2026-12-20, it79 at 1e-4: td_lambda 0.7 (0.532 vs 0.9 over 1024
        #   games, and 0.536 vs the 0.9 line's it179); 0.5 was no better
        td_lambda=0.7,
        value_logits=True,
        load_checkpoint_path='checkpoints/selfplay_20260907_15:12:49_00100.pkl',
    )
    # key=value command-line arguments override the settings above,
    # e.g. max_num_iters=12 'learning_rate_schedule=[[0,3.0e-5]]'
    config = Config(**{**config.model_dump(), **OmegaConf.to_container(OmegaConf.from_cli())})
    if jax.process_index() == 0:
        print(config)

    env = pgx.make(config.env_id)


    # this is specific to backgammon
    utilities = jnp.array(config.outcome_utilities, dtype=jnp.float32)

    def value_to_scalar(value):
        probs = jax.nn.softmax(value, axis=-1)
        return jnp.sum(probs * utilities, axis=-1)

    target_dtype = jnp.float32
    if config.model_dtype == "float16":
        target_dtype = jnp.float16
    elif config.model_dtype == "bfloat16":
        target_dtype = jnp.bfloat16
    if target_dtype != jnp.float32:
        set_mixed_precision_policy(target_dtype)

    def forward_fn(x, is_eval=False):
        net = AZNet(
            num_actions=env.num_actions,
            num_channels=config.num_channels,
            num_blocks=config.num_layers,
            kernel_shape=BACKGAMMON_KERNEL_SHAPE,
            resnet_v2=config.resnet_v2,
            train_policy_network=config.train_policy_network,
            num_value_channels=config.num_value_channels,
            value_tanh=not config.value_logits,
            dtype=target_dtype,
        )
        policy_out, value_out = net(x, is_training=not is_eval, test_local_stats=False)
        return policy_out, value_out

    forward = hk.without_apply_rng(hk.transform_with_state(forward_fn))
    # LR ladder: piecewise-constant schedule by optimizer step (falls back to
    # the scalar learning_rate when no schedule is configured)
    if config.learning_rate_schedule:
        lrs = [lr for _, lr in config.learning_rate_schedule]
        boundaries = [s for s, _ in config.learning_rate_schedule][1:]
        lr_schedule = optax.join_schedules(
            [optax.constant_schedule(lr) for lr in lrs], boundaries=boundaries
        )
        optimizer = optax.adam(learning_rate=lr_schedule)
    else:
        optimizer = optax.adam(learning_rate=config.learning_rate)

    # both strategies drive selfplay moves and seed-position generation alike
    if config.strategy_name == "fullturn":
        print("Using full turn strategy")
        strategy = BackgammonFullTurnStrategy(env)
    elif config.strategy_name == "two_ply":
        print("Using 2-ply strategy")
        strategy = BackgammonTwoPlyStrategy(env)
    else:
        raise ValueError(f"unknown strategy_name: {config.strategy_name!r} (expected 'two_ply' or 'fullturn')")

    class AZNetEvaluatorWrapper(AZNetEvaluator):
        def __init__(self, config=None):
            nonlocal forward, value_to_scalar
            super().__init__(forward, value_to_scalar, config)

    selfplay = make_selfplay_fn(forward, value_to_scalar, env, config, strategy, AZNetEvaluatorWrapper)
    compute_loss_input = make_compute_loss_input_fn(reward_transform, config)
    if config.expected_targets:
        assert config.expected_targets % config.expected_targets_chunk == 0, \
            "expected_targets must be a multiple of expected_targets_chunk"
        expected_target_fn = make_expected_target_fn(
            forward, env, config, strategy, AZNetEvaluatorWrapper, reward_transform)
    if config.rollout_decisions:
        assert config.rollout_screened % config.rollout_batch == 0, \
            "rollout_screened must be a multiple of rollout_batch"
        from examples.gnubg.gnubg_match import GnubgPool
        rollout_fn = make_rollout_target_fn(forward, env, config, strategy, AZNetEvaluatorWrapper)
        decisions_fn = make_decision_fn(env, config, strategy, AZNetEvaluatorWrapper)
        rollout_buffer = RolloutBuffer(config.rollout_max_age)
        gnubg_pool = GnubgPool(config.rollout_gnubg_workers, gnubg_scoring(config.outcome_utilities))

    loss_fn = make_loss_fn(forward, value_to_scalar, env, config)
    train = make_train_fn(optimizer, loss_fn)
    evaluate = make_evaluate_fn(forward, value_to_scalar, env, config, strategy, AZNetEvaluatorWrapper)

    if jax.process_index() == 0:
        wandb.init(project="pgx-az", config=config.model_dump(), mode='offline')

    # Initialize model and opt_state
    dummy_state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 2))
    dummy_input = dummy_state.observation
    model = forward.init(jax.random.PRNGKey(0), dummy_input)  # (params, state)

    if config.load_checkpoint_path:
        if jax.process_index() == 0:
            print(f"Loading checkpoint from {config.load_checkpoint_path}...")
        with open(config.load_checkpoint_path, "rb") as f:
            checkpoint_data = pickle.load(f)
        if isinstance(checkpoint_data, dict) and "model" in checkpoint_data:
            model = checkpoint_data["model"]
            ckpt_value_logits = checkpoint_data.get("config", {}).get("value_logits", False)
            if ckpt_value_logits and not config.value_logits:
                raise ValueError("checkpoint has a value_logits head; set value_logits=True")
        else:
            model = checkpoint_data
        # params and state are float32 (older checkpoints stored bfloat16)
        params, model_state = jax.tree_util.tree_map(
            lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x, model)
        model = (squeeze_width1_conv_kernels(params), model_state)

    opt_state = optimizer.init(params=model[0])

    mesh = jax.sharding.Mesh(numpy.array(devices), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x',))
    model, opt_state = jax.tree_util.tree_map(
        lambda x: jax.device_put(jnp.stack([x] * num_devices), sharding),
        (model, opt_state)
    )

    champion_pool = [jax.tree_util.tree_map(lambda x: x[0], model)] * config.num_champions
    # training iteration at which each pool member became a champion ("init" =
    # the loaded starting checkpoint); parallel to champion_pool, oldest first
    champion_tags = ["init"] * config.num_champions

    start_time = datetime.datetime.now().astimezone() # use local host timezone
    start_time = start_time.strftime("%Y%m%d_%H:%M:%S")
    checkpointer = Checkpointer(config.checkpoint_base_path, start_time,
                                config.checkpoint_minutes, config.checkpoint_keep_recent)

    # Initialize logging dict
    iteration: int = 0
    hours: float = 0.0  # time inside iterations (excludes evaluation)
    loop_start = time.time()
    frames: int = 0
    log = {"iteration": iteration, "hours": hours, "frames": frames}

    host_seed = config.seed + jax.process_index()
    rng_key = jax.random.PRNGKey(host_seed)
    while True:
        if iteration > 0 and iteration % config.new_champion_iters == 0:
            model_0 = jax.tree_util.tree_map(lambda x: x[0], model)
            champion_pool.append(model_0)
            champion_tags.append(iteration)
            if len(champion_pool) > config.num_champions:
                champion_pool.pop(0)
                champion_tags.pop(0)

        if iteration % config.eval_interval == 0:
            # Stack champions in the pool
            stacked_champions = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *champion_pool)
            # Replicate champions to all devices
            champions_replicated = jax.tree_util.tree_map(
                lambda x: jax.device_put(jnp.stack([x] * num_devices), sharding),
                stacked_champions
            )

            # Evaluation
            st_eval = time.time()
            rng_key, subkey = jax.random.split(rng_key)
            keys = jax.random.split(subkey, num_devices)
            model_config = NNConfig(model_params=model[0], model_state=model[1], micro_batch_size=config.micro_batch_size)
            R = evaluate(champions_replicated, keys, model_config)

            # per-champion breakdown: games are laid out champion-major within
            # each device, so R (D, k*g) reshapes to (D, k, g); pos0 = oldest
            # champion, pos{k-1} = newest.  A healthy run shows win_rate
            # increasing against OLDER champions while staying ~50% vs the
            # newest one.
            k = len(champion_pool)
            games_per_champ = R.shape[-1] // k
            R_by_champ = numpy.asarray(R).reshape(R.shape[0], k, games_per_champ)
            # win rates are over decided games: games cut off at max_num_steps
            # (draw_rate) come in duplicate pairs and would bias them below 0.5
            decided_win_rate = lambda r: float((r > 0).sum() / max((r != 0).sum(), 1))
            champ_log = {
                f"now": datetime.datetime.now().astimezone().strftime("%Y%m%d_%H:%M:%S"),
                f"eval/vs_champions/avg_R": R.mean().item(),
                f"eval/vs_champions/win_rate": decided_win_rate(numpy.asarray(R)),
                f"eval/vs_champions/draw_rate": ((R == 0).sum() / R.size).item(),
                f"eval/vs_champions/lose_rate": ((R < 0).sum() / R.size).item(),
            }
            for pos in range(k):
                R_c = R_by_champ[:, pos, :]
                champ_log[f"eval/vs_champions/pos{pos}_win_rate"] = decided_win_rate(R_c)
                champ_log[f"eval/champions/pos{pos}_iter"] = str(champion_tags[pos])
            log.update(champ_log)
            log["eval/seconds"] = time.time() - st_eval

        final = iteration >= config.max_num_iters or bool(config.max_hours and (time.time() - loop_start) / SECONDS_PER_HOUR >= config.max_hours)
        if jax.process_index() == 0 and iteration > 0 and checkpointer.due(final):
            model_0, opt_state_0 = jax.tree_util.tree_map(lambda x: x[0], (model, opt_state))
            log['checkpoint_path'] = checkpointer.save(iteration, {
                "config": config.model_dump(),
                "rng_key": rng_key,
                "model": jax.device_get(model_0),
                "opt_state": jax.device_get(opt_state_0),
                "iteration": iteration,
                "frames": frames,
                "hours": hours,
                "pgx.__version__": pgx.__version__,
                "env_id": env.id,
                "env_version": env.version,
            })

        if jax.process_index() == 0:
            print(log)
            wandb.log(log)

        if final:
            break

        iteration += 1
        log = {"iteration": iteration}
        st = time.time()

        # Selfplay
        if jax.process_index() == 0:
            print('  generating positions...')
        rng_key, subkey, pool_key = jax.random.split(rng_key, 3)
        starting_positions_pool = generate_positions_pool(pool_key, env, strategy, config)

        if jax.process_index() == 0:
            print('  starting selfplay...')
        keys = jax.random.split(subkey, num_devices)
        model_config = NNConfig(model_params=model[0], model_state=model[1], micro_batch_size=config.micro_batch_size)
        data: SelfplayOutput = selfplay(model_config, keys, starting_positions_pool)
        samples: Sample = compute_loss_input(data)

        # selfplay diagnostics: game length and finish rate react to the
        # temperature schedule and seed mix (high-temperature games finish
        # faster and more decisively; unfinished games hit max_num_steps)
        if jax.process_index() == 0:
            term = numpy.asarray(data.terminated)[0]  # (steps, batch) of device 0
            first_term = numpy.where(term.any(axis=0), term.argmax(axis=0), -1)
            finished = first_term >= 0
            log["selfplay/mean_game_length"] = float(first_term[finished].mean()) if finished.any() else 0.0
            log["selfplay/unfinished_rate"] = float((~finished).mean())

        if jax.process_index() == 0:
            print('  shuffle make minibatches...')
        # Shuffle samples and make minibatches
        samples = jax.device_get(samples)  # (#devices, batch, max_num_steps, ...)
        log["selfplay/seconds"] = time.time() - st
        frames += samples.obs.shape[0] * samples.obs.shape[1] * samples.obs.shape[2] * jax.process_count()
        samples = jax.tree_util.tree_map(lambda x: x.reshape((-1, *x.shape[3:])), samples)
        if config.rollout_decisions:
            if jax.process_index() == 0:
                print('  rolling out flagged decisions...')
            st_ro = time.time()
            params_0 = jax.tree_util.tree_map(lambda x: x[0], model)
            rng_key, ro_key = jax.random.split(rng_key)
            log.update(rollout_buffer_step(
                samples, NNConfig(model_params=params_0[0], model_state=params_0[1],
                                  micro_batch_size=config.micro_batch_size),
                ro_key, iteration, rollout_buffer, decisions_fn, rollout_fn, gnubg_pool, config))
            log["rollout/seconds"] = time.time() - st_ro
        if config.expected_targets:
            # train only on sampled turn-end afterstates, with roll-averaged targets
            if jax.process_index() == 0:
                print('  computing expected targets...')
            st_exp = time.time()
            eligible = numpy.flatnonzero(samples.is_turn_end & samples.mask & ~samples.is_chance_node)
            rng_key, pick_key, exp_key = jax.random.split(rng_key, 3)
            pick = numpy.asarray(jax.random.choice(
                pick_key, eligible, (config.expected_targets,), replace=eligible.size < config.expected_targets))
            samples = jax.tree_util.tree_map(lambda x: x[pick], samples)
            params_0 = jax.tree_util.tree_map(lambda x: x[0], model)
            expected = expected_target_fn(
                NNConfig(model_params=params_0[0], model_state=params_0[1], micro_batch_size=config.micro_batch_size),
                jnp.asarray(samples.board), exp_key)
            # a winning move's afterstate is the final board: keep its exact outcome target
            value_tgt = numpy.where(samples.terminated[:, numpy.newaxis], samples.value_tgt,
                                    numpy.asarray(expected).astype(samples.value_tgt.dtype))
            samples = samples._replace(value_tgt=value_tgt)
            samples = jax.tree_util.tree_map(
                lambda x: numpy.concatenate([x] * config.expected_targets_epochs), samples)
            log["expected_targets/seconds"] = time.time() - st_exp
        local_training_batch_size = config.training_batch_size // jax.process_count()
        if config.rollout_decisions and len(rollout_buffer):
            # buffer rows make up rollout_mix of the training set, in whole minibatches
            n_buf = int(samples.obs.shape[0] * config.rollout_mix / (1.0 - config.rollout_mix))
            n_buf -= n_buf % local_training_batch_size
            if n_buf:
                rng_key, buf_key = jax.random.split(rng_key)
                extra = rollout_buffer.samples(n_buf, buf_key, samples)
                samples = jax.tree_util.tree_map(lambda a, b: numpy.concatenate([a, b]), samples, extra)
        rng_key, subkey = jax.random.split(rng_key)
        ixs = jax.random.permutation(subkey, jnp.arange(samples.obs.shape[0]))
        samples = jax.tree_util.tree_map(lambda x: x[ixs], samples)  # shuffle
        num_updates = samples.obs.shape[0] // local_training_batch_size
        minibatches = jax.tree_util.tree_map(
            lambda x: x.reshape((num_updates, num_devices, -1) + x.shape[1:]), samples
        )

        if jax.process_index() == 0:
            print('  starting training...')
        # Training
        st_train = time.time()
        policy_losses, value_losses = [], []
        for i in range(num_updates):
            minibatch: Sample = jax.tree_util.tree_map(lambda x: x[i], minibatches)
            model, opt_state, policy_loss, value_loss = train(model, opt_state, minibatch)
            policy_losses.append(policy_loss.mean().item())
            value_losses.append(value_loss.mean().item())
        log["train/seconds"] = time.time() - st_train
        policy_loss = sum(policy_losses) / len(policy_losses)
        value_loss = sum(value_losses) / len(value_losses)

        et = time.time()
        hours += (et - st) / SECONDS_PER_HOUR
        log.update(
            {
                "train/policy_loss": policy_loss,
                "train/value_loss": value_loss,
                "hours": hours,
                "frames": frames,
            }
        )


if __name__ == "__main__":
    main_selfplay()
