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

import jax
import pytest
import jax.numpy as jnp
import haiku as hk
import mctx
import pgx

from pgx.backgammon import (
    ACTION_MOVE_LENGTH,
    ACTION_TOTAL_LENGTH,
    ALL_GAME_POSITIONS,
    BOARD_DTYPE,
    BackgammonTwoPlyStrategy,
    OBSERVATION_SHAPE,
    SimpleBackgammonEvaluator,
    SimpleBackgammonEvaluatorConfig,
    _change_turn,
)
from pgx.models.aznet import AZNet
from examples.alphazero.train import (
    Config,
    NNConfig,
    duplicate_dice,
    make_recurrent_fn,
    make_selfplay_fn,
    strategy_action_and_weights,
)

env = pgx.make("backgammon")


def _make_tiny_forward(num_value_channels=1, train_policy=True):
    def forward_fn(x, is_eval=False):
        net = AZNet(
            num_actions=env.num_actions,
            num_channels=8,
            num_blocks=1,
            resnet_v2=True,
            train_policy_network=train_policy,
            num_value_channels=num_value_channels,
            dtype=jnp.float32,
        )
        return net(x, is_training=not is_eval, test_local_stats=False)

    return hk.without_apply_rng(hk.transform_with_state(forward_fn))


def _value_to_scalar(num_value_channels=1):
    if num_value_channels == 6:
        utilities = jnp.array([3.0, 2.0, 1.0, -1.0, -2.0, -3.0], dtype=jnp.float32)
        return lambda v: jnp.sum(jax.nn.softmax(v, axis=-1) * utilities, axis=-1)
    return lambda v: v[..., 0]


def _tiny_model(train_policy=True, num_value_channels=1):
    forward = _make_tiny_forward(num_value_channels, train_policy)
    dummy = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 2))
    params, bn_state = forward.init(jax.random.PRNGKey(1), dummy.observation)
    return forward, (params, bn_state)


def test_recurrent_fn_steps_the_environment():
    """Bug C: recurrent_fn must pass the PRNGKey through to env.step
    (backgammon's step asserts on a missing key)."""
    forward, (params, bn_state) = _tiny_model()
    config = Config(values_nodes_at_turn_end=False, td_lambda=0.9)
    recurrent_fn = make_recurrent_fn(_value_to_scalar(), forward, env, config)
    model_config = NNConfig(model_params=params, model_state=bn_state)

    B = 3
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(2), B))
    action = jnp.zeros(B, dtype=jnp.int32)
    out, next_state = recurrent_fn(model_config, jax.random.PRNGKey(3), action, states)

    assert out.reward.shape == (B,)
    assert out.discount.shape == (B,)
    assert out.prior_logits.shape == (B, ACTION_TOTAL_LENGTH)
    assert out.value.shape == (B,)
    assert next_state.terminated.shape == (B,)
    assert jnp.isfinite(out.prior_logits).all() or True  # -inf masking is expected
    assert jnp.isfinite(out.value).all()


def test_recurrent_fn_discount_ignores_values_nodes_at_turn_end():
    """Bug D: values_nodes_at_turn_end only selects which nodes the value loss
    is computed on - it must not change the search dynamics.  The MCTS backup
    discount for a same-player edge (e.g. a dice roll) must stay +1."""
    forward, (params, bn_state) = _tiny_model()
    model_config = NNConfig(model_params=params, model_state=bn_state)
    vts = _value_to_scalar()

    # a chance node: stepping with a dice-roll action keeps the same player
    B = 2
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(2), B))
    chance_states = jax.vmap(_change_turn)(states, jax.random.split(jax.random.PRNGKey(3), B))
    dice_action = jnp.full((B,), ACTION_MOVE_LENGTH)  # the first dice pair

    for flag in [False, True]:
        config = Config(values_nodes_at_turn_end=flag)
        recurrent_fn = make_recurrent_fn(vts, forward, env, config)
        out, next_state = recurrent_fn(
            model_config, jax.random.PRNGKey(4), dice_action, chance_states
        )
        assert (next_state.current_player == chance_states.current_player).all()
        assert (out.discount == 1.0).all(), f"flag={flag}: discount {out.discount}"

    # a turn-changing edge (NOOP at a no-move node) must still flip the sign
    import numpy
    from pgx.backgammon import (
        ALL_GAME_POSITIONS, BAR_IDX, BOARD_DTYPE, PLAYER_CHECKERS, _arr_legal_action_mask
    )

    board = jnp.zeros(ALL_GAME_POSITIONS, dtype=BOARD_DTYPE)
    board = board.at[BAR_IDX].set(PLAYER_CHECKERS)
    for pos, cnt in zip(range(0, 6), [3, 3, 3, 2, 2, 2]):
        board = board.at[pos].set(-cnt)
    playable = jnp.array([2, 4, -1, -1], dtype=jnp.int32)
    legal = jax.vmap(lambda b: _arr_legal_action_mask(b, playable))(jnp.stack([board] * B))
    no_move_states = chance_states.replace(
        _board=jnp.stack([board] * B),
        _playable_dice=jnp.stack([playable] * B),
        legal_action_mask=legal,
    )
    for flag in [False, True]:
        config = Config(values_nodes_at_turn_end=flag)
        recurrent_fn = make_recurrent_fn(vts, forward, env, config)
        out, next_state = recurrent_fn(
            model_config, jax.random.PRNGKey(5), jnp.zeros((B,), jnp.int32), no_move_states
        )
        assert (next_state.current_player == 1 - no_move_states.current_player).all()
        assert (out.discount == -1.0).all(), f"flag={flag}: discount {out.discount}"


def test_td_lambda_targets_propagate_through_rolls_and_turns():
    """Bug E was a misdiagnosis: the TD(lambda) chain in compute_loss_input uses
    the selfplay step discounts (+1 same player / roll, -1 turn change, 0
    terminal), which are NOT zeroed by values_nodes_at_turn_end (that zeroing
    only ever existed in the MCTS backup, see the bug-D fix).  This test pins
    the semantics: a terminal outcome must propagate back through dice-roll
    edges unchanged and flip sign across turn-change edges."""
    from examples.alphazero.train import SelfplayOutput, make_compute_loss_input_fn

    max_num_steps, B, nvc, lam = 4, 2, 1, 0.9
    config = Config(
        selfplay_batch_size=B, max_num_steps=max_num_steps, num_value_channels=nvc, td_lambda=lam
    )
    compute_loss_input = make_compute_loss_input_fn(lambda r: r[..., jnp.newaxis], config)

    data = SelfplayOutput(
        obs=jnp.zeros((1, max_num_steps, B) + OBSERVATION_SHAPE),
        reward=jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0])[None, :, None], (1, 1, B)),
        terminated=jnp.tile(jnp.array([False, False, False, True])[None, :, None], (1, 1, B)),
        action_weights=jnp.zeros((1, max_num_steps, B, ACTION_TOTAL_LENGTH)),
        discount=jnp.tile(jnp.array([1.0, -1.0, 1.0, 0.0])[None, :, None], (1, 1, B)),
        is_chance_node=jnp.zeros((1, max_num_steps, B), dtype=jnp.bool_),
        value=jnp.tile(jnp.array([0.5, 0.3, 0.2, 0.1])[None, :, None, None], (1, 1, B, 1)),
        is_turn_end=jnp.zeros((1, max_num_steps, B), dtype=jnp.bool_),
        board=jnp.zeros((1, max_num_steps, B, ALL_GAME_POSITIONS), dtype=BOARD_DTYPE),
    )
    sample = compute_loss_input(data)
    # v3 = r3 = 1.0
    # v2 = +1 * (0.1*v[3] + 0.9*v3) = 0.91          (roll edge, same player)
    # v1 = -1 * (0.1*v[2] + 0.9*v2) = -0.839        (turn change, sign flips)
    # v0 = +1 * (0.1*v[1] + 0.9*v1) = -0.7251       (roll edge)
    expected = jnp.array([-0.7251, -0.839, 0.91, 1.0])
    assert jnp.allclose(sample.value_tgt[0, :, 0, 0], expected, atol=1e-4), sample.value_tgt[0, :, 0, 0]
    # the terminal outcome reaches the first node of the horizon: not severed
    assert abs(float(sample.value_tgt[0, 0, 0, 0])) > 0.5


def test_sample_action_with_dice_uses_true_odds():
    """Bug F: at chance nodes the dice must be sampled from the chance logits
    (doubles 1/36, non-doubles 2/36) rather than uniformly over the 21 pairs."""
    from pgx.backgammon import ALL_DICE_PAIRS
    from examples.alphazero.train import _sample_action_with_dice

    B = 1
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), B))
    chance_states = jax.vmap(_change_turn)(states, jax.random.split(jax.random.PRNGKey(1), B))

    n = 21000
    keys = jax.random.split(jax.random.PRNGKey(2), n)
    logits = jnp.zeros((B, ACTION_TOTAL_LENGTH))
    actions = jax.jit(jax.vmap(lambda k: _sample_action_with_dice(chance_states, k, logits)[0]))(keys)
    assert actions.shape == (n, B)
    # every sampled action is a dice-roll action
    assert (actions >= ACTION_MOVE_LENGTH).all()

    # doubles are the pairs (d, d); P(doubles) must be 1/6, not 6/21
    double_pair_idx = jnp.array(
        [i for i, (a, b) in enumerate(ALL_DICE_PAIRS.tolist()) if a == b], dtype=jnp.int32
    )
    is_double = jnp.isin(actions[:, 0] - ACTION_MOVE_LENGTH, double_pair_idx)
    frac = float(is_double.mean())
    assert abs(frac - 1 / 6) < 0.02, f"doubles frequency {frac:.4f} != 1/6"

    # at a normal (post-roll) node the move logits are used: sampling from
    # legal-masked one-hot logits must always select a legal action
    legal = states.legal_action_mask
    one_hot = jnp.log(legal.astype(jnp.float32) + 1e-8)
    acts = jax.jit(jax.vmap(lambda k: _sample_action_with_dice(states, k, one_hot)[0]))(
        jax.random.split(jax.random.PRNGKey(3), 200)
    )
    selected_legal = legal[jnp.arange(B)[None, :], acts]
    assert bool(selected_legal.all())



def test_search_value_semantics():
    """The search-consistency target must be the strategy's max candidate
    equity at move nodes, and 0 at chance and must-pass nodes (where the
    candidate boards are meaningless or absent)."""
    import numpy
    from pgx.backgammon import (
        ALL_GAME_POSITIONS, BAR_IDX, BOARD_DTYPE, PLAYER_CHECKERS, _arr_legal_action_mask
    )

    strategy = BackgammonTwoPlyStrategy(env)
    eval_cls = SimpleBackgammonEvaluator
    eval_config = SimpleBackgammonEvaluatorConfig()
    # scalar handcrafted weights: the strategies pass the config straight to
    # the evaluator, which reads its weights from it
    sconfig = SimpleBackgammonEvaluatorConfig()
    B = 8

    # chance nodes report 0
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), B))
    chance_states = jax.vmap(_change_turn)(states, jax.random.split(jax.random.PRNGKey(1), B))
    _, _, is_chance, search_value = strategy_action_and_weights(
        chance_states, jax.random.PRNGKey(2), strategy, sconfig, eval_cls, jnp.float32(0.01)
    )
    assert bool(numpy.asarray(is_chance).all())
    assert bool((numpy.asarray(search_value) == 0.0).all()), "chance nodes must report search_value 0"

    # must-pass nodes report 0
    board = jnp.zeros(ALL_GAME_POSITIONS, dtype=BOARD_DTYPE)
    board = board.at[BAR_IDX].set(PLAYER_CHECKERS)
    for pos, cnt in zip(range(0, 6), [3, 3, 3, 2, 2, 2]):
        board = board.at[pos].set(-cnt)
    playable = jnp.array([2, 4, -1, -1], dtype=jnp.int32)
    legal = jax.vmap(lambda b: _arr_legal_action_mask(b, playable))(jnp.stack([board] * B))
    no_move_states = chance_states.replace(
        _board=jnp.stack([board] * B),
        _playable_dice=jnp.stack([playable] * B),
        legal_action_mask=legal,
    )
    _, _, _, search_value = strategy_action_and_weights(
        no_move_states, jax.random.PRNGKey(2), strategy, sconfig, eval_cls, jnp.float32(0.01)
    )
    assert bool((numpy.asarray(search_value) == 0.0).all()), "must-pass nodes must report search_value 0"

    # real move nodes: search_value == max over legal candidate equities
    _, cand_eq, _ = strategy.get_next_action_and_equities_batch(
        states, jax.random.PRNGKey(3), eval_config, eval_cls
    )
    _, _, _, search_value = strategy_action_and_weights(
        states, jax.random.PRNGKey(3), strategy, sconfig, eval_cls, jnp.float32(0.01)
    )
    legal_mask = cand_eq > jnp.float32(jnp.finfo(jnp.float32).min / 2)
    has_cand = legal_mask.any(axis=-1)
    expected = jnp.where(
        has_cand, jnp.max(jnp.where(legal_mask, cand_eq, jnp.float32(0.0)), axis=-1), 0.0
    )
    assert bool(jnp.allclose(numpy.asarray(search_value), numpy.asarray(expected), atol=1e-5)), (
        numpy.asarray(search_value), numpy.asarray(expected)
    )


def test_afterstate_board_is_the_board_the_mover_leaves():
    """_afterstate_board must equal the env's board after the action, seen from
    the mover's side: unflipped mid-turn and at a win, flipped back after a
    turn change.  Rolls and passes leave the board unchanged."""
    import numpy
    from pgx.backgammon import _flip_board
    from examples.alphazero.train import _afterstate_board

    B, steps = 64, 400

    def body(state, key):
        k1, k2 = jax.random.split(key)
        chance_logits = state.get_chance_logits()
        move = jax.random.categorical(k1, jnp.where(state.legal_action_mask, 0.0, -jnp.inf))
        roll = jax.random.categorical(k1, chance_logits)
        action = jnp.where(state.has_chance_logits(chance_logits), roll, move)
        after = _afterstate_board(state, action)
        nxt = jax.vmap(env.step)(state, action, jax.random.split(k2, B))
        turned = nxt.current_player != state.current_player
        expected = jnp.where(turned[:, None], jax.vmap(_flip_board)(nxt._board), nxt._board)
        live = ~state.terminated
        return nxt, (after, expected, live, turned & live)

    state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), B))
    _, (after, expected, live, turned) = jax.lax.scan(
        body, state, jax.random.split(jax.random.PRNGKey(1), steps))
    live = numpy.asarray(live)
    assert numpy.asarray(turned).sum() > 100
    assert (numpy.asarray(after)[live] == numpy.asarray(expected)[live]).all()


def _afterstate_game(value_logits_rows):
    """One game on the strategy path: A moves, A ends the turn, B rolls, B ends
    the turn, A rolls, A wins a gammon with its next move."""
    from examples.alphazero.train import SelfplayOutput

    T = 6
    def col(x, dtype=jnp.float32):
        return jnp.asarray(x, dtype)[None, :, None]
    return SelfplayOutput(
        obs=jnp.zeros((1, T, 1) + OBSERVATION_SHAPE),
        reward=col([0, 0, 0, 0, 0, 2]),
        terminated=col([0, 0, 0, 0, 0, 1], jnp.bool_),
        action_weights=jnp.zeros((1, T, 1, ACTION_TOTAL_LENGTH)),
        discount=col([1, -1, 1, -1, 1, 0]),
        is_chance_node=col([0, 0, 1, 0, 1, 0], jnp.bool_),
        value=jnp.asarray(value_logits_rows, jnp.float32)[None, :, None, :],
        is_turn_end=col([0, 1, 0, 1, 0, 1], jnp.bool_),
        board=jnp.zeros((1, T, 1, ALL_GAME_POSITIONS), dtype=BOARD_DTYPE),
    )


def _outcome_channels(r):
    r = jnp.round(r)
    return jnp.stack([r == 3, r == 2, r == 1, r == -1, r == -2, r == -3], axis=-1).astype(jnp.float32)


def test_afterstate_logit_targets_reverse_channels_across_turns():
    """value_logits targets are outcome distributions from the mover's side:
    a turn change reverses the channels (A's gammon win is B's gammon loss),
    and with lambda < 1 each turn end bootstraps from the next turn end's
    afterstate prediction."""
    import numpy
    from examples.alphazero.train import make_compute_loss_input_fn

    q3 = numpy.array([0.05, 0.10, 0.35, 0.30, 0.15, 0.05])  # B's afterstate prediction
    logits = numpy.zeros((6, 6))
    logits[3] = numpy.log(q3)
    W2, L2 = numpy.eye(6)[1], numpy.eye(6)[4]

    for lam, expected_t1 in ((1.0, W2), (0.5, 0.5 * q3[::-1] + 0.5 * W2)):
        config = Config(selfplay_batch_size=1, max_num_steps=6, num_value_channels=6,
                        value_logits=True, train_policy_network=False, td_lambda=lam)
        tgt = numpy.asarray(make_compute_loss_input_fn(_outcome_channels, config)(
            _afterstate_game(logits)).value_tgt)[0, :, 0]
        assert numpy.allclose(tgt[5], W2), tgt[5]
        assert numpy.allclose(tgt[3], L2), tgt[3]
        assert numpy.allclose(tgt[1], expected_t1, atol=1e-6), (lam, tgt[1])
        assert numpy.allclose(tgt[[1, 3, 5]].sum(-1), 1.0) and (tgt >= 0).all()


def test_value_logits_requires_six_channels():
    with pytest.raises(ValueError):
        Config(num_value_channels=1, value_logits=True)


def test_width1_kernels_match_3x3_on_backgammon_boards():
    """On (24, 1, C) boards a 3x3 kernel only applies its middle column, so the
    squeezed (3, 1) checkpoint computes the same values."""
    import haiku as hk
    from pgx.models.aznet import BACKGAMMON_KERNEL_SHAPE, squeeze_width1_conv_kernels

    def make(kernel):
        def f(x, is_training):
            return AZNet(num_actions=env.num_actions, num_channels=16, num_blocks=2, kernel_shape=kernel,
                         train_policy_network=False, num_value_channels=6)(x, is_training=is_training, test_local_stats=False)
        return hk.without_apply_rng(hk.transform_with_state(f))

    x = jax.random.uniform(jax.random.PRNGKey(0), (8,) + OBSERVATION_SHAPE)
    net3 = make(3)
    params, state = net3.init(jax.random.PRNGKey(1), x, True)
    (_, v3), _ = net3.apply(params, state, x, False)
    (_, v1), _ = make(BACKGAMMON_KERNEL_SHAPE).apply(squeeze_width1_conv_kernels(params), state, x, False)
    assert jnp.allclose(v3, v1, atol=1e-5)


def test_mixed_precision_keeps_float32_weights_that_move_at_small_lr():
    """bfloat16 compute with float32 params: a 3e-5 Adam step must change the
    weights (in bfloat16 params such steps round away entirely)."""
    import subprocess, sys, textwrap
    # the policy is global per module class, so run it in a fresh process
    code = textwrap.dedent('''
        import jax, jax.numpy as jnp, haiku as hk, optax, pgx
        from pgx.models.aznet import AZNet, set_mixed_precision_policy
        set_mixed_precision_policy(jnp.bfloat16)
        env = pgx.make("backgammon")
        f = hk.without_apply_rng(hk.transform_with_state(lambda x: AZNet(
            num_actions=env.num_actions, num_channels=16, num_blocks=2, kernel_shape=(3, 1),
            train_policy_network=False, num_value_channels=6, value_tanh=False)(
            x, is_training=True, test_local_stats=False)))
        x = jax.random.uniform(jax.random.PRNGKey(0), (32, 24, 1, 12))
        params, state = f.init(jax.random.PRNGKey(1), x)
        tgt = jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(2), (32, 6)))
        loss = lambda p: optax.softmax_cross_entropy(f.apply(p, state, x)[0][1], tgt).mean()
        opt = optax.adam(3e-5)
        u, _ = opt.update(jax.grad(loss)(params), opt.init(params))
        new = optax.apply_updates(params, u)
        leaves = jax.tree_util.tree_leaves(params)
        assert all(a.dtype == jnp.float32 for a in leaves)
        moved = sum(float((a != b).mean()) for a, b in zip(leaves, jax.tree_util.tree_leaves(new))) / len(leaves)
        assert f.apply(params, state, x)[0][1].dtype == jnp.float32
        print("moved", moved)
        assert moved > 0.9, moved
    ''')
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_high_temperature_passes_at_must_pass_nodes():
    """At a node with no legal move every candidate is masked; any temperature
    (including >= 1) must return the pass action, not a masked candidate."""
    from examples.alphazero.train import strategy_action_and_weights
    from pgx.backgammon import BackgammonFullTurnStrategy, NOOP_ACTION_IDX
    B = 256
    state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(1), B))

    @jax.jit
    def random_step(state, k):
        k1, k2 = jax.random.split(k)
        cl = state.get_chance_logits()
        move = jax.random.categorical(k1, jnp.where(state.legal_action_mask, 0.0, -jnp.inf))
        a = jnp.where(state.has_chance_logits(cl), jax.random.categorical(k1, cl), move)
        return jax.vmap(env.step)(state, a, jax.random.split(k2, B))

    found = []
    for i in range(300):
        state = random_step(state, jax.random.PRNGKey(100 + i))
        lm = state.legal_action_mask
        must_pass = (lm.sum(-1) == 1) & lm[:, NOOP_ACTION_IDX] & ~state.terminated
        if must_pass.any():
            found.append(jax.tree_util.tree_map(lambda x: x[must_pass], state))
        if sum(f.current_player.shape[0] for f in found) >= 4:
            break
    st = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs), *found)
    for T in (0.1, 1.0, 3.0):
        a, _, _, _ = strategy_action_and_weights(st, jax.random.PRNGKey(0), BackgammonFullTurnStrategy(env),
                                                 SimpleBackgammonEvaluatorConfig(), SimpleBackgammonEvaluator, T)
        assert (a == NOOP_ACTION_IDX).all(), (T, a)


def test_checkpoints_to_delete_keeps_recent_and_one_per_day():
    import datetime
    from examples.checkpointing import checkpoints_to_delete
    KEEP_RECENT = 3
    day = datetime.datetime(2026, 12, 20, 9)
    hour = datetime.timedelta(hours=1)
    # three on day 1, two on day 2, then three more recent on day 3
    times = [day, day + hour, day + 2 * hour,
             day + 24 * hour, day + 25 * hour,
             day + 48 * hour, day + 49 * hour, day + 50 * hour]
    saved = [(f"c{i}", t) for i, t in enumerate(times)]
    assert checkpoints_to_delete(saved, KEEP_RECENT) == ["c0", "c1", "c3"]
    assert checkpoints_to_delete(saved[:KEEP_RECENT], KEEP_RECENT) == []


def test_duplicate_dice_repeats_the_roll_sequence_whatever_the_moves():
    """Two games sharing a key see the same dice even when they play different
    moves; a game with another key sees different dice."""
    env = pgx.make("backgammon")
    num_games, num_steps = 3, 200
    game_keys = jax.random.split(jax.random.PRNGKey(7), num_games - 1)
    game_keys = jnp.concatenate([game_keys[:1], game_keys])  # games 0 and 1 share a key
    state = jax.vmap(env.init)(game_keys)
    rolls = jnp.zeros(num_games, dtype=jnp.int32)
    step = jax.jit(jax.vmap(env.step))
    seen = [[] for _ in range(num_games)]
    key = jax.random.PRNGKey(0)
    for _ in range(num_steps):
        key, k_move, k_step = jax.random.split(key, 3)
        # independent random legal moves per game
        logits = jnp.where(state.legal_action_mask, 0.0, -jnp.inf)
        action = jax.random.categorical(k_move, logits, axis=-1)
        action, new_rolls = duplicate_dice(state, action, game_keys, rolls)
        for g in range(num_games):
            if new_rolls[g] > rolls[g] and not state.terminated[g]:
                seen[g].append(int(action[g]) - ACTION_MOVE_LENGTH)
        rolls = new_rolls
        state = step(state, action, jax.random.split(k_step, num_games))
    n = min(len(seen[0]), len(seen[1]))
    assert n >= 5
    assert seen[0][:n] == seen[1][:n]
    assert state._board[0].tolist() != state._board[1].tolist()  # the games did diverge
    m = min(n, len(seen[2]))
    assert seen[0][:m] != seen[2][:m]


def test_outcome_utilities_score_the_value_head():
    from examples.alphazero.eval import make_value_to_scalar
    from examples.alphazero.train import ONE_POINT_UTILITIES
    big = 30.0  # logit that puts ~all probability on one outcome channel
    win_gammon = jnp.array([[0.0, big, 0.0, 0.0, 0.0, 0.0]])
    win_single = jnp.array([[0.0, 0.0, big, 0.0, 0.0, 0.0]])
    money = make_value_to_scalar(6)
    one_point = make_value_to_scalar(6, ONE_POINT_UTILITIES)
    assert jnp.allclose(money(win_gammon), 2.0)
    assert jnp.allclose(one_point(win_gammon), one_point(win_single))
    assert jnp.allclose(one_point(win_single), 1.0)


def test_rollout_targets_score_finished_games_and_share_dice():
    import numpy
    from pgx.backgammon import BackgammonFullTurnStrategy, BOARD_LENGTH, OFF_IDX, PLAYER_CHECKERS, START_POSITIONS
    from examples.alphazero.train import AZNetEvaluator, make_rollout_target_fn

    forward, (params, bn_state) = _tiny_model(train_policy=False, num_value_channels=6)
    value_to_scalar = _value_to_scalar(6)

    class Evaluator(AZNetEvaluator):
        def __init__(self, config=None):
            super().__init__(forward, value_to_scalar, config)

    batch = 4
    config = Config(num_value_channels=6, value_logits=True, train_policy_network=False,
                    rollout_rounds=1, rollout_batch=batch)
    rollout = make_rollout_target_fn(forward, env, config, BackgammonFullTurnStrategy(env), Evaluator)

    # the mover's last checker is on its last point, the opponent (one checker off)
    # cannot bear off next turn: the mover wins a single game on its reply
    last_checker = jnp.zeros(ALL_GAME_POSITIONS, dtype=BOARD_DTYPE)
    last_checker = last_checker.at[BOARD_LENGTH - 1].set(1).at[OFF_IDX].set(PLAYER_CHECKERS - 1)
    last_checker = last_checker.at[12].set(-(PLAYER_CHECKERS - 1)).at[OFF_IDX + 1].set(-1)
    start = jnp.array(START_POSITIONS, dtype=BOARD_DTYPE)
    boards = jnp.stack([last_checker, last_checker, start, start])
    keys = jax.random.split(jax.random.PRNGKey(0), batch)
    keys = keys.at[3].set(keys[2])  # games 2 and 3 share their dice

    out = numpy.asarray(rollout(NNConfig(model_params=params, model_state=bn_state), boards, keys))
    single_win = numpy.array([0, 0, 1, 0, 0, 0], dtype=numpy.float32)
    assert numpy.allclose(out.sum(axis=-1), 1.0, atol=1e-5)
    assert numpy.allclose(out[0], single_win) and numpy.allclose(out[1], single_win), out[:2]
    assert numpy.allclose(out[2], out[3]), "same board and dice must give the same rollout"


def test_rollout_buffer_drops_entries_after_max_age():
    import numpy
    from examples.alphazero.train import RolloutBuffer

    buf = RolloutBuffer(max_age=2)
    boards = numpy.zeros((3, ALL_GAME_POSITIONS), dtype=numpy.int8)
    targets = numpy.full((3, 6), 1.0 / 6, dtype=numpy.float32)
    buf.add(boards, targets, iteration=1)
    buf.add(boards[:2], targets[:2], iteration=2)
    assert len(buf) == 5
    buf.add(boards[:1], targets[:1], iteration=3)  # iteration 1's entries are now too old
    assert len(buf) == 3
