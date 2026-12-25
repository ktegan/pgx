"""Fixed-position benchmark: grade a checkpoint's moves on a fixed set of positions.

  build GRADES_TSV POSITIONS_TSV   positions (with their dice) from a gnubg_match.py --grade-out
                                   file, each with gnubg's value of its own best move
  run CKPT POSITIONS_TSV OUT_TSV [--ref REF_OUT_TSV]
                                   the checkpoint's full-turn greedy move in every position, graded
                                   by gnubg (loss = gnubg's best value minus ours); with --ref, the
                                   paired difference against another checkpoint's run

Every checkpoint meets the same positions with the same dice, so differences between
checkpoints are paired and far less noisy than results of games, which also need many more
gnubg evaluations.  --scoring and --plies must match the build.

Run from the pgx repo root:
  PYTHONPATH=. .venv/bin/python examples/gnubg/position_bench.py run CKPT POSITIONS OUT
"""
import argparse, os, time

import jax, jax.numpy as jnp, numpy as np

from examples.alphazero.eval import load_model, make_config_net_evaluator_cls
from examples.alphazero.train import NNConfig
from examples.gnubg.gnubg_match import (GnubgPool, Request, SCORINGS, CLASS_NAMES, DIE_OFFSET, from_gnubg,
                                        to_gnubg)
from pgx.backgammon import (Backgammon, BackgammonFullTurnStrategy, ACTION_MOVE_LENGTH, ALL_DICE_PAIRS,
                            BOARD_DTYPE, _change_turn, _flip_board)

# grades TSV columns (gnubg_match.py) and positions TSV columns
G_DICE, G_BEFORE = 2, 4
P_CLASS, P_DICE, P_BEST, P_BEFORE = 0, 1, 2, 3
DICE_PAIR_INDEX = {tuple(int(x) for x in p): i for i, p in enumerate(np.asarray(ALL_DICE_PAIRS))}


def build(args):
    rows = [l.rstrip("\n").split("\t") for l in open(args.grades)]
    before = [[int(x) for x in r[G_BEFORE].split()] for r in rows]
    dice = [(int(r[G_DICE][0]), int(r[G_DICE][1])) for r in rows]
    pool = GnubgPool(args.workers, args.scoring)
    # "G" needs a played move: grade the position's own board, only v_best and the class are kept
    grades = pool.grade([Request(args.plies, d1, d2, b, b) for (d1, d2), b in zip(dice, before)])
    pool.close()
    with open(args.positions, "w") as f:
        f.write(f"# scoring={args.scoring} plies={args.plies} source={os.path.basename(args.grades)}\n")
        for (d1, d2), b, (c, vb, _, _) in zip(dice, before, grades):
            f.write(f"{c}\t{d1}{d2}\t{vb:.5f}\t{' '.join(map(str, b))}\n")
    print(f"{len(rows)} positions -> {args.positions}")


def make_best_board_fn(env, model, chunk, micro):
    """Jitted: boards to move from (mover's view) + dice pair indices -> the full-turn strategy's
    board after its best move (mover's view)."""
    strategy = BackgammonFullTurnStrategy(env)
    eval_cls = make_config_net_evaluator_cls(model)

    def one_chunk(boards, rolls, params, bn):
        keys = jax.random.split(jax.random.PRNGKey(0), chunk)
        state = jax.vmap(env.init)(keys)
        # the previous mover's afterstate, so that the turn change hands this board to the mover
        state = jax.vmap(_change_turn)(state.replace(_board=jax.vmap(_flip_board)(boards)), keys)
        state = jax.vmap(env.step)(state, rolls + ACTION_MOVE_LENGTH, keys)
        cfg = NNConfig(model_params=params, model_state=bn, micro_batch_size=micro)
        return strategy.full_turn_details(state, cfg, eval_cls).best_board

    @jax.jit
    def best_boards(boards, rolls, params, bn):
        b = boards.reshape(-1, chunk, boards.shape[-1]); r = rolls.reshape(-1, chunk)
        return jax.lax.map(lambda a: one_chunk(*a, params, bn), (b, r)).reshape(boards.shape)

    return best_boards


def run(args):
    header = open(args.positions).readline().strip()
    assert f"scoring={args.scoring} plies={args.plies} " in header + " ", f"{args.positions} was built as: {header}"
    rows = [l.rstrip("\n").split("\t") for l in open(args.positions) if not l.startswith("#")]
    before = np.stack([from_gnubg([int(x) for x in r[P_BEFORE].split()]) for r in rows])
    dice = [(int(r[P_DICE][0]), int(r[P_DICE][1])) for r in rows]
    rolls = np.array([DICE_PAIR_INDEX[tuple(sorted((d1 - DIE_OFFSET, d2 - DIE_OFFSET)))] for d1, d2 in dice])
    v_best = np.array([float(r[P_BEST]) for r in rows])

    t0 = time.time()
    env = Backgammon()
    model = load_model(args.checkpoint, env, utilities=SCORINGS[args.scoring])
    pad = (-len(rows)) % args.chunk
    fn = make_best_board_fn(env, model, args.chunk, args.micro)
    ours = np.asarray(fn(jnp.asarray(np.concatenate([before, before[:pad]]), BOARD_DTYPE),
                         jnp.asarray(np.concatenate([rolls, rolls[:pad]])), model.params, model.bn_state))[:len(rows)]
    t_moves = time.time() - t0

    pool = GnubgPool(args.workers, args.scoring)
    v_ours = np.array(pool.values([Request(args.plies, d1, d2, to_gnubg(o)) for (d1, d2), o in zip(dice, ours)]))
    pool.close()
    loss = np.maximum(v_best - v_ours, 0)
    with open(args.out, "w") as f:
        f.write(f"# {os.path.basename(args.checkpoint)} {header.removeprefix('# ')}\n")
        for l, o in zip(loss, ours):
            f.write(f"{l:.5f}\t{' '.join(map(str, to_gnubg(o)))}\n")

    names = np.array([CLASS_NAMES.get(int(r[P_CLASS]), f"class {r[P_CLASS]}") for r in rows])
    print(f"{os.path.basename(args.checkpoint)}: {len(rows)} positions, moves {t_moves:.0f}s, "
          f"grading {time.time() - t0 - t_moves:.0f}s")
    print(f"  loss/move {loss.mean():.5f} +/- {loss.std(ddof=1) / np.sqrt(len(loss)):.5f}   "
          + "  ".join(f"{n} {loss[names == n].mean():.5f}" for n in sorted(set(names))))
    if args.ref:
        ref = [l.rstrip("\n").split("\t") for l in open(args.ref) if not l.startswith("#")]
        d = loss - np.array([float(r[0]) for r in ref])
        differ = np.mean([r[1] != " ".join(map(str, to_gnubg(o))) for r, o in zip(ref, ours)])
        print(f"  vs {os.path.basename(args.ref)}: {d.mean():+.5f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.5f} "
              f"(paired), moves differ in {differ:.3f} of positions")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("grades"); b.add_argument("positions")
    r = sub.add_parser("run"); r.add_argument("checkpoint"); r.add_argument("positions"); r.add_argument("out")
    r.add_argument("--ref", default=None)
    r.add_argument("--chunk", type=int, default=128)
    r.add_argument("--micro", type=int, default=128)
    for p in (b, r):
        p.add_argument("--scoring", choices=list(SCORINGS), default="money")
        p.add_argument("--plies", type=int, default=2)
        p.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    build(args) if args.cmd == "build" else run(args)


if __name__ == "__main__":
    main()
