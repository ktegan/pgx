# Copyright 2026 The Pgx Authors. All Rights Reserved.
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

"""Distill the hand-written heuristic (SimpleBackgammonEvaluator) into the
selfplay network.  The network, its outputs and the checkpoint format match
examples/alphazero/train.py, so a distill checkpoint is a valid
load_checkpoint_path there and loads in eval.py.

Data: heuristic full-turn self-play.  Value nodes are turn-end afterstates
(the board after the mover's full move, from the mover's perspective), the
same nodes train.py trains on.  Target: the heuristic's score of that board
mapped to an outcome distribution [W3 W2 W1 L1 L2 L3] by a calibration table
(the mean outcome of heuristic self-play games per score quantile bin); a
game-winning afterstate gets its actual outcome."""

import datetime
import time
from typing import List, NamedTuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy
import optax
import pgx
from pydantic import BaseModel, ConfigDict

from examples.alphazero.train import _afterstate_board, strategy_action_and_weights
from examples.checkpointing import SECONDS_PER_HOUR, Checkpointer
from pgx.backgammon import (
    BackgammonFullTurnStrategy,
    SimpleBackgammonEvaluator,
    _make_observation,
)
from pgx.models.aznet import AZNet, BACKGAMMON_KERNEL_SHAPE, set_mixed_precision_policy

OUTCOME_POINTS = jnp.array([3, 2, 1, -1, -2, -3])  # value channel order
NUM_OUTCOMES = 6


class Config(BaseModel):
    env_id: pgx.EnvId = "backgammon"
    seed: int = 0
    max_num_iters: int = 3000
    max_hours: float = 0.0  # > 0: also stop after this many hours of iterations
    # network: the train.py selfplay network
    num_channels: int = 256
    num_layers: int = 12
    resnet_v2: bool = True
    num_value_channels: int = NUM_OUTCOMES
    value_logits: bool = True
    train_policy_network: bool = False
    model_dtype: str = "bfloat16"
    # heuristic selfplay; each game moves at one temperature (heuristic equity
    # units) drawn uniformly from move_temperatures
    selfplay_batch_size: int = 256
    max_num_steps: int = 1024
    move_temperatures: List[float] = [0.0, 0.05, 0.2]
    # calibration of heuristic scores to outcome distributions
    calibration_batches: int = 8
    calibration_bins: int = 64
    # training
    training_batch_size: int = 1024
    learning_rate: float = 1e-3
    checkpoint_base_path: str = "checkpoints/distill"
    checkpoint_minutes: float = 60.0
    checkpoint_keep_recent: int = 3

    model_config = ConfigDict(extra='forbid')


class Rollout(NamedTuple):  # leaves (steps, batch, ...)
    board: jnp.ndarray       # afterstate board, mover's perspective
    score: jnp.ndarray       # heuristic score of board for the mover
    turn_end: jnp.ndarray    # board is a turn-end afterstate of a live game
    terminated: jnp.ndarray  # this move ended the game
    mover: jnp.ndarray
    rewards: jnp.ndarray     # (steps, batch, 2) rewards of this step


def outcome_one_hot(points):
    return (jnp.round(points)[..., jnp.newaxis] == OUTCOME_POINTS).astype(jnp.float32)


def make_forward(env, config):
    dtype = jnp.bfloat16 if config.model_dtype == "bfloat16" else jnp.float32
    if dtype != jnp.float32:
        set_mixed_precision_policy(dtype)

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
            dtype=dtype,
        )
        return net(x, is_training=not is_eval, test_local_stats=False)
    return hk.without_apply_rng(hk.transform_with_state(forward_fn))


def make_rollout_fn(env, config):
    strategy = BackgammonFullTurnStrategy(env)
    evaluator = SimpleBackgammonEvaluator()
    temperatures = jnp.asarray(config.move_temperatures)
    B = config.selfplay_batch_size

    def step_fn(carry, key):
        state, temperature = carry
        k_act, k_step = jax.random.split(key)
        action, _, _, _ = strategy_action_and_weights(
            state, k_act, strategy, evaluator.config, SimpleBackgammonEvaluator, temperature)
        alive = ~state.terminated
        is_chance = state.has_chance_logits(state.get_chance_logits())
        board = _afterstate_board(state, action)
        nxt = jax.vmap(env.step)(state, action, jax.random.split(k_step, B))
        turn_end = alive & ~is_chance & ((nxt.current_player != state.current_player) | nxt.terminated)
        return (nxt, temperature), Rollout(
            board=board,
            score=evaluator.eval(state.replace(_board=board)),
            turn_end=turn_end,
            terminated=nxt.terminated & alive,
            mover=state.current_player,
            rewards=jnp.where(alive[:, jnp.newaxis], nxt.rewards, 0.0),
        )

    @jax.jit
    def rollout(key):
        k_init, k_temp, k_steps = jax.random.split(key, 3)
        state = jax.vmap(env.init)(jax.random.split(k_init, B))
        temperature = temperatures[jax.random.randint(k_temp, (B,), 0, temperatures.shape[0])]
        _, data = jax.lax.scan(step_fn, (state, temperature), jax.random.split(k_steps, config.max_num_steps))
        return data
    return rollout


def mover_outcomes(data: Rollout):
    """(steps, batch) final points of each game for that step's mover, and
    whether the game finished within the rollout."""
    final = data.rewards.sum(axis=0)  # (batch, 2)
    finished = data.terminated.any(axis=0)
    points = numpy.take_along_axis(final[numpy.newaxis], data.mover[..., numpy.newaxis].astype(int), axis=-1)[..., 0]
    return points, numpy.broadcast_to(finished, points.shape)


def fit_calibration(scores, points, num_bins):
    """Quantile bins of heuristic score -> (bin median scores, mean outcome distribution per bin)."""
    edges = numpy.quantile(scores, numpy.linspace(0.0, 1.0, num_bins + 1))
    bins = numpy.clip(numpy.searchsorted(edges, scores, side="right") - 1, 0, num_bins - 1)
    onehot = numpy.asarray(outcome_one_hot(points))
    centers = numpy.array([numpy.median(scores[bins == b]) for b in range(num_bins)])
    dists = numpy.stack([onehot[bins == b].mean(axis=0) for b in range(num_bins)])
    return centers, dists


def calibrated_targets(scores, centers, dists):
    """Outcome distribution per score, piecewise linear between bin medians."""
    return jnp.stack([jnp.interp(scores, centers, dists[:, k]) for k in range(dists.shape[1])], axis=-1)


def train_distill(env, config):
    forward = make_forward(env, config)
    rollout = make_rollout_fn(env, config)
    optimizer = optax.adam(learning_rate=config.learning_rate)
    rng_key = jax.random.PRNGKey(config.seed)

    # calibration: heuristic score -> outcome distribution, from finished games
    scores, points = [], []
    for _ in range(config.calibration_batches):
        rng_key, k = jax.random.split(rng_key)
        data = jax.device_get(rollout(k))
        p, finished = mover_outcomes(data)
        keep = data.turn_end & ~data.terminated & finished
        scores.append(data.score[keep])
        points.append(p[keep])
    centers, dists = fit_calibration(numpy.concatenate(scores), numpy.concatenate(points), config.calibration_bins)
    centers, dists = jnp.asarray(centers), jnp.asarray(dists)
    print("calibration: P(win) by score bin", numpy.round(numpy.asarray(dists[:, :3].sum(-1)), 2).tolist())

    def loss_fn(params, model_state, boards, targets):
        obs = jax.vmap(_make_observation)(boards)
        (_, value), model_state = forward.apply(params, model_state, obs, is_eval=False)
        loss = optax.softmax_cross_entropy(value.astype(jnp.float32), targets).mean()
        return loss, model_state

    @jax.jit
    def train_step(model, opt_state, boards, targets):
        params, model_state = model
        (loss, model_state), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, model_state, boards, targets)
        updates, opt_state = optimizer.update(grads, opt_state)
        return (optax.apply_updates(params, updates), model_state), opt_state, loss

    dummy = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 2)).observation
    model = forward.init(jax.random.PRNGKey(config.seed), dummy)
    opt_state = optimizer.init(model[0])

    start_time = datetime.datetime.now().astimezone().strftime("%Y%m%d_%H:%M:%S")
    checkpointer = Checkpointer(config.checkpoint_base_path, start_time,
                                config.checkpoint_minutes, config.checkpoint_keep_recent)
    iteration, hours, frames = 0, 0.0, 0
    while True:
        iteration += 1
        st = time.time()
        rng_key, k_roll, k_perm = jax.random.split(rng_key, 3)
        data = jax.device_get(rollout(k_roll))
        p, _ = mover_outcomes(data)
        sel = data.turn_end
        boards, score, won = data.board[sel], data.score[sel], data.terminated[sel]
        targets = numpy.where(won[:, numpy.newaxis], numpy.asarray(outcome_one_hot(p[sel])),
                              numpy.asarray(calibrated_targets(jnp.asarray(score), centers, dists)))
        perm = numpy.asarray(jax.random.permutation(k_perm, boards.shape[0]))
        n = boards.shape[0] // config.training_batch_size * config.training_batch_size
        losses = []
        for i in range(0, n, config.training_batch_size):
            idx = perm[i:i + config.training_batch_size]
            model, opt_state, loss = train_step(model, opt_state, jnp.asarray(boards[idx]), jnp.asarray(targets[idx]))
            losses.append(float(loss))
        hours += (time.time() - st) / SECONDS_PER_HOUR
        frames += sel.sum()
        # cross-entropy floor: the targets' own entropy
        entropy = float(-(targets * numpy.log(numpy.clip(targets, 1e-12, None))).sum(-1).mean())
        log = {"iteration": iteration, "distill/value_loss": sum(losses) / max(len(losses), 1),
               "distill/target_entropy": entropy, "distill/samples": int(sel.sum()),
               "distill/mean_target_pwin": float(targets[:, :3].sum(-1).mean()), "hours": hours}
        final = iteration >= config.max_num_iters or bool(config.max_hours and hours >= config.max_hours)
        if checkpointer.due(final):
            log["checkpoint_path"] = checkpointer.save(iteration, {
                "config": config.model_dump(),
                "model": jax.device_get(model),
                "opt_state": jax.device_get(opt_state),
                "iteration": iteration,
                "frames": int(frames),
                "hours": hours,
                "calibration": {"centers": numpy.asarray(centers), "dists": numpy.asarray(dists)},
                "pgx.__version__": pgx.__version__,
                "env_id": env.id,
                "env_version": env.version,
            })
        print(log, flush=True)
        if final:
            return model
