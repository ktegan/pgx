"""Games of a checkpoint vs gnubg, scored as cubeless money games (--scoring money:
gammons 2, backgammons 3, no cube) or as 1-point matches (--scoring 1point: every
win worth 1).  Both gnubg and the network play for the chosen scoring.

With --grade, every network move is also graded by gnubg at --plies: the mover's
value (money: cubeless equity, 1point: P(win)) after gnubg's best move minus after
the network's move, summarised per gnubg position class (and saved per move to
--grade-out).

The network plays with the full-turn greedy strategy (as in eval.py --mode
fullturn --temperature 0).  gnubg picks its whole turn with findbestmove at
--plies; each gnubg move is replayed as pgx micro-actions, and a move pgx
rejects aborts the run, so both programs play by the same rules.

Needs gnubg on PATH.  Run from the pgx repo root:
  PYTHONPATH=. .venv/bin/python examples/gnubg/gnubg_match.py CKPT --games 1024 --plies 0
"""
import argparse, itertools, os, subprocess, time
from typing import NamedTuple, Optional, Sequence

import jax, jax.numpy as jnp, numpy as np

from examples.alphazero.eval import EvalConfig, load_model, make_fullturn_choose_actions
from examples.alphazero.train import MONEY_UTILITIES, ONE_POINT_UTILITIES
from pgx.backgammon import (Backgammon, BAR_IDX, OFF_IDX, BOARD_LENGTH, HOME_BOARD_LENGTH, MAX_MOVES, DOUBLE_MOVES,
                            NUM_DICE, PLAYER_CHECKERS, ALL_GAME_POSITIONS, SRC_BAR, SRC_BOARD_OFFSET, DICE_SIDES,
                            ACTION_MOVE_LENGTH, _flip_board)

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
SCORINGS = {"money": MONEY_UTILITIES, "1point": ONE_POINT_UTILITIES}

# gnubg boards: per player BOARD_LENGTH point counts (1-based points in moves) then the bar
GNUBG_SIDE = BOARD_LENGTH + 1
GNUBG_BAR = BOARD_LENGTH          # index of the bar within a side
GNUBG_BAR_POINT = BOARD_LENGTH + 1  # move source for the bar
GNUBG_OFF_POINT = 0               # move destination for bearing off
GNUBG_FIRST_POINT = 1             # moves use 1-based points
DIE_OFFSET = 1                    # gnubg dice are 1..6, pgx's 0..5

# gnubg positionclass ids
GNUBG_BEAROFF_CLASSES = (4, 5, 6, 7)
GNUBG_CLASS_RACE, GNUBG_CLASS_CRASHED, GNUBG_CLASS_CONTACT = 8, 9, 10
CLASS_NAMES = {**{c: "bearoff" for c in GNUBG_BEAROFF_CLASSES},
               GNUBG_CLASS_RACE: "race", GNUBG_CLASS_CRASHED: "crashed", GNUBG_CLASS_CONTACT: "contact"}

MADE_POINT = 2               # checkers that make a point
BACKGAME_ANCHORS = 2         # anchors in the opponent's home board that make a back game
STRONG_BOARD_POINTS = 4      # made home-board points that make entering from the bar hard
LOSS_THRESHOLDS = (0.02, 0.05)  # report the share of moves losing more than these
MAX_CANDIDATES = 64          # pgx micro-action sequences tried per gnubg move
REQUESTS_IN_FLIGHT = 64      # requests sent to a gnubg worker before reading its answers


class Request(NamedTuple):
    plies: int
    d1: int
    d2: int
    before: Sequence[int]            # gnubg board before the move
    after: Optional[Sequence[int]] = None  # gnubg board after the played move, mover's orientation


class GnubgPool:
    def __init__(self, n, scoring):
        env = {**os.environ, "GNUBG_SCORING": scoring}
        self.procs = [subprocess.Popen(["gnubg", "-q", "-t", "-p", WORKER], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
                      for _ in range(n)]

    def best_moves(self, requests):
        """-> list of [(from, to), ...] per request."""
        out = self.ask("M", requests)
        return [list(zip(v[::2], v[1::2])) for v in out]

    def grade(self, requests):
        """-> list of (class, v_best, v_ours, gnubg's best move [(from, to), ...]) per request."""
        out = []
        for c, vb, vo, *m in self.ask("G", requests, float):
            m = [int(x) for x in m]
            out.append((int(c), vb, vo, list(zip(m[::2], m[1::2]))))
        return out

    def values(self, requests):
        """requests with `before` = the board after a move (mover's orientation) -> the mover's values."""
        return [v[0] for v in self.ask("V", requests, float)]

    def ask(self, cmd, requests, conv=int):
        # rounds of at most REQUESTS_IN_FLIGHT per worker: with everything written up front, a
        # worker blocked on a full stdout pipe stops reading stdin and both sides wait forever
        n = len(self.procs)
        out = []
        for start in range(0, len(requests), n * REQUESTS_IN_FLIGHT):
            chunk = requests[start:start + n * REQUESTS_IN_FLIGHT]
            for i, r in enumerate(chunk):
                fields = [cmd, r.plies, r.d1, r.d2, *r.before, *(r.after if r.after is not None else [])]
                self.procs[i % n].stdin.write(" ".join(map(str, fields)) + "\n")
            for p in self.procs:
                p.stdin.flush()
            for i in range(len(chunk)):  # each worker answers its requests in order
                p = self.procs[i % n]
                while True:
                    line = p.stdout.readline()
                    if not line:
                        raise RuntimeError("gnubg worker exited")
                    if line.startswith("@@"):
                        break
                out.append([conv(x) for x in line.split()[1:]])
        return out

    def close(self):
        for p in self.procs:
            p.stdin.close(); p.wait()


def to_gnubg(board):
    """pgx board (mover's view: +mover moving 0 -> 23, -opponent) -> gnubg (opponent, on roll)."""
    me = [0] * GNUBG_SIDE; opp = [0] * GNUBG_SIDE
    for i in range(BOARD_LENGTH):
        if board[i] > 0: me[BOARD_LENGTH - 1 - i] = int(board[i])  # pgx idx i = mover's point 24 - i
        if board[i] < 0: opp[i] = int(-board[i])                   # = opponent's point i + 1
    me[GNUBG_BAR] = int(board[BAR_IDX]); opp[GNUBG_BAR] = int(-board[BAR_IDX + 1])
    return opp + me


def from_gnubg(b):
    """gnubg board (opponent side, then mover side) -> pgx board in the mover's view."""
    opp, me = b[:GNUBG_SIDE], b[GNUBG_SIDE:]
    board = np.zeros(ALL_GAME_POSITIONS, np.int32)
    for p in range(BOARD_LENGTH):
        board[BOARD_LENGTH - 1 - p] += me[p]
        board[p] -= opp[p]
    board[BAR_IDX] = me[GNUBG_BAR]; board[BAR_IDX + 1] = -opp[GNUBG_BAR]
    board[OFF_IDX] = PLAYER_CHECKERS - sum(me); board[OFF_IDX + 1] = -(PLAYER_CHECKERS - sum(opp))
    return board


def apply_gnubg_move(b, move):
    """gnubg board before a move (opponent, mover) -> after it, same orientation."""
    opp, me = list(b[:GNUBG_SIDE]), list(b[GNUBG_SIDE:])
    for f, t in move:
        me[f - GNUBG_FIRST_POINT] -= 1
        if t > GNUBG_OFF_POINT:
            me[t - GNUBG_FIRST_POINT] += 1
            hit = BOARD_LENGTH - t  # the opponent's index of our point t
            if opp[hit] == 1:
                opp[hit] = 0; opp[GNUBG_BAR] += 1
    return opp + me


def tags(before):
    """Extra labels from the gnubg board before the move."""
    opp, me = before[:GNUBG_SIDE], before[GNUBG_SIDE:]
    t = []
    opp_home = range(BOARD_LENGTH - HOME_BOARD_LENGTH, BOARD_LENGTH)
    if sum(1 for p in opp_home if me[p] >= MADE_POINT) >= BACKGAME_ANCHORS:
        t.append(f"backgame ({BACKGAME_ANCHORS}+ anchors in opp home)")
    if me[GNUBG_BAR] > 0 and sum(1 for p in range(HOME_BOARD_LENGTH) if opp[p] >= MADE_POINT) >= STRONG_BOARD_POINTS:
        t.append(f"on bar vs {STRONG_BOARD_POINTS}+ point board")
    return t


def candidate_sequences(moves, dice):
    """pgx micro-action sequences for a gnubg move: submove orders x bear-off die choices."""
    seqs = []
    for perm in itertools.permutations(moves):
        options = []
        for f, t in perm:
            src = SRC_BAR if f == GNUBG_BAR_POINT else (BOARD_LENGTH - f) + SRC_BOARD_OFFSET
            dies = [f - t] if t > GNUBG_OFF_POINT else sorted({d for d in dice if d >= f}, key=lambda d: d != f)
            options.append([src * DICE_SIDES + d - DIE_OFFSET for d in dies])
        seqs.extend(itertools.product(*options))
    return list(dict.fromkeys(seqs))


def report_grades(graded, path, units):
    groups = {}
    for c, vb, vo, tg, _ in graded:
        for g in [CLASS_NAMES.get(c, f"class {c}")] + tg + ["all"]:
            groups.setdefault(g, []).append(vb - vo)
    total = sum(max(l, 0) for l in groups["all"])
    print(f"\nnetwork moves graded by gnubg: {units} lost per move vs gnubg's best")
    print(f"{'group':36s} {'moves':>7s} {'mean loss':>10s} "
          + " ".join(f"{'>' + str(x):>7s}" for x in LOSS_THRESHOLDS) + f" {'share of loss':>14s}")
    for g, ls in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        a = np.maximum(np.array(ls), 0)
        print(f"{g:36s} {len(a):7d} {a.mean():10.4f} "
              + " ".join(f"{(a > x).mean():7.3f}" for x in LOSS_THRESHOLDS) + f" {a.sum() / max(total, 1e-9):14.3f}")
    if path:
        with open(path, "w") as f:
            for c, vb, vo, tg, r in graded:
                f.write("\t".join([str(c), f"{vb - vo:.5f}", f"{r.d1}{r.d2}", ";".join(tg),
                                    " ".join(map(str, r.before)), " ".join(map(str, r.after))]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--games", type=int, default=1024)
    ap.add_argument("--plies", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--grade-out", default=None)
    ap.add_argument("--scoring", choices=list(SCORINGS), default="money")
    args = ap.parse_args()
    money = args.scoring == "money"

    env = Backgammon()
    model = load_model(args.checkpoint, env, utilities=SCORINGS[args.scoring])
    cfg = EvalConfig(mode="fullturn", temperature=0.0, batch_size=args.batch)
    choose = jax.jit(make_fullturn_choose_actions(env, model, model, cfg))
    step = jax.jit(lambda s, a, k: jax.vmap(env.step)(s, a, jax.random.split(k, a.shape[0])))
    init = jax.jit(lambda k: jax.vmap(env.init)(jax.random.split(k, args.batch)))
    move_key = jax.random.PRNGKey(args.seed)  # move actions are deterministic, any key works

    def try_seqs(state1, seqs, lens):
        def one(seq, n):
            def body(i, c):
                s, ok = c
                a = seq[i]
                ok = ok & jnp.where(i < n, s.legal_action_mask[a], True)
                s = jax.lax.cond(i < n, lambda: env.step(s, a, move_key), lambda: s)
                return s, ok
            s, ok = jax.lax.fori_loop(0, MAX_MOVES, body, (state1, jnp.bool_(True)))
            done = s.terminated | s.has_chance_logits_recalc() | ~s.legal_action_mask[DICE_SIDES:ACTION_MOVE_LENGTH].any()
            return ok & done
        return jax.vmap(one)(seqs, lens)
    try_seqs = jax.jit(try_seqs)

    pool = GnubgPool(args.workers, args.scoring)
    key = jax.random.PRNGKey(args.seed)
    nn_wins = played = 0
    nn_points = 0.0
    gnubg_moves = 0
    graded = []  # (class, v_best, v_ours, tags, request)
    t0 = time.time()
    while played < args.games:
        key, k_init = jax.random.split(key)
        state = init(k_init)
        pid_nn = (played // args.batch) % env.num_players
        queues = [[] for _ in range(args.batch)]
        rewards = np.zeros(args.batch)
        pending = {}  # game -> (dice, gnubg board) of the network's turn in progress
        to_grade = []
        for _ in range(args.max_steps):
            term = np.asarray(state.terminated)
            if term.all():
                break
            cur = np.asarray(state.current_player)
            chance = np.asarray(state.has_chance_logits_recalc())
            played_n = np.asarray(state._played_dice_num)
            gn = ~term & (cur != pid_nn) & ~chance
            plan = [i for i in np.nonzero(gn & (played_n == 0))[0] if not queues[i]]
            if plan:
                boards = np.asarray(state._board); dice = np.asarray(state._dice) + DIE_OFFSET
                moves = pool.best_moves([Request(args.plies, dice[i, 0], dice[i, 1], to_gnubg(boards[i]))
                                         for i in plan])
                for i, mv in zip(plan, moves):
                    die_uses = DOUBLE_MOVES // NUM_DICE if dice[i, 0] == dice[i, 1] else 1
                    seqs = candidate_sequences(mv, list(dice[i]) * die_uses)
                    if len(seqs) > MAX_CANDIDATES:
                        raise RuntimeError(f"too many candidate sequences for {mv}")
                    pad = np.zeros((MAX_CANDIDATES, MAX_MOVES), np.int32); lens = np.zeros(MAX_CANDIDATES, np.int32)
                    for j, s in enumerate(seqs):
                        pad[j, :len(s)] = s; lens[j] = len(s)
                    ok = np.asarray(try_seqs(jax.tree_util.tree_map(lambda x: x[i], state), pad, lens))[:len(seqs)]
                    if not ok.any():
                        raise RuntimeError(f"gnubg move {mv} dice {dice[i]} not legal in pgx; board {boards[i].tolist()}")
                    queues[i] = list(seqs[int(np.argmax(ok))]) or [None]
                gnubg_moves += len(plan)
            if args.grade:
                nn_start = ~term & (cur == pid_nn) & ~chance & (played_n == 0)
                if nn_start.any():
                    boards = np.asarray(state._board); dice = np.asarray(state._dice) + DIE_OFFSET
                    for i in np.nonzero(nn_start)[0]:
                        if i not in pending:
                            pending[i] = (dice[i], to_gnubg(boards[i]))
            key, k_choose, k_step = jax.random.split(key, 3)
            action, _ = choose(state, k_choose, model.params, model.bn_state, model.params, model.bn_state, jnp.int32(pid_nn))
            action = np.asarray(action).copy()
            for i in np.nonzero(gn)[0]:
                # an emptied queue means gnubg passed: keep the strategy's NOOP
                a = queues[i].pop(0) if queues[i] else None
                if a is not None:
                    action[i] = a
            state = step(state, jnp.asarray(action), k_step)
            rewards += np.asarray(state.rewards[:, pid_nn])
            if pending:
                term2 = np.asarray(state.terminated); cur2 = np.asarray(state.current_player)
                boards = np.asarray(state._board)
                for i in [i for i in pending if term2[i] or cur2[i] != pid_nn]:
                    (d1, d2), before = pending.pop(i)
                    # back to the mover's view
                    after = boards[i] if term2[i] else np.asarray(_flip_board(jnp.asarray(boards[i])))
                    to_grade.append(Request(args.plies, d1, d2, before, to_gnubg(after)))
        else:
            raise RuntimeError("max steps reached")
        if to_grade:
            for r, (c, vb, vo, _) in zip(to_grade, pool.grade(to_grade)):
                graded.append((c, vb, vo, tags(r.before), r))
        n = min(args.batch, args.games - played)
        nn_wins += int((rewards[:n] > 0).sum())
        nn_points += float(rewards[:n].sum())
        played += n
        p = nn_wins / played
        print(f"{played} games: network wins {nn_wins} ({p:.3f} +/- {2 * (p * (1 - p) / played) ** 0.5:.3f}), "
              f"{gnubg_moves} gnubg moves, {time.time() - t0:.0f}s", flush=True)
    pool.close()
    if args.grade:
        report_grades(graded, args.grade_out, "cubeless equity" if money else "P(win)")
    points = f" points_per_game={nn_points / played:+.3f}" if money else ""
    print(f"RESULT {os.path.basename(args.checkpoint)} vs gnubg {args.plies}-ply ({args.scoring}): "
          f"win_rate={nn_wins / played:.3f}{points} games={played}")


if __name__ == "__main__":
    main()
