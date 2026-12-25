# Runs inside gnubg (gnubg -q -t -p worker.py), reading one request per line.
# GNUBG_SCORING=money (default): cubeless money play, gammons 2 and backgammons 3 (Jacoby off);
# GNUBG_SCORING=1point: a 1-point match, every win worth 1.
# Boards are gnubg's: 25 opponent counts then 25 counts of the player on roll, index 24 = bar.
#   "M plies d1 d2 board50"          -> "@@ f1 t1 f2 t2 ..."  best move (1-based points, 25 = bar, 0 = off)
#   "G plies d1 d2 before50 after50" -> "@@ class v_best v_ours f1 t1 ..."  grade a played move: the
#       mover's value (money: cubeless equity, 1point: P(win)) after gnubg's best move and after the
#       played move (after50 is in the mover's orientation, both evaluated at the same plies
#       findbestmove used), gnubg's class of the position before the move, and gnubg's best move
#   "V plies d1 d2 after50"          -> "@@ v"  the mover's value after a move (after50 in the mover's
#       orientation, the opponent on roll), as v_ours of "G"; the dice are ignored
import os, sys, gnubg

BOARD_POINTS = 24             # points per side; a side's index BOARD_POINTS is its bar
SIDE = BOARD_POINTS + 1       # counts per player
BOARD = 2 * SIDE              # one gnubg board: opponent side, then the side on roll
FIRST_POINT = 1               # moves use 1-based points
OFF_POINT = 0                 # move destination for bearing off
HEADER = 3                    # plies d1 d2 before the board(s) in a request
P_WIN, P_WIN_GAMMON, P_WIN_BACKGAMMON, P_LOSE_GAMMON, P_LOSE_BACKGAMMON = range(5)  # gnubg.evaluate outputs

MONEY = os.environ.get("GNUBG_SCORING", "money") == "money"
gnubg.command('set player 0 human'); gnubg.command('set player 1 human')
if MONEY:
    gnubg.command('set jacoby off')
    gnubg.command('new session')
else:
    gnubg.command('new match 1')
ci = gnubg.cubeinfo()
out = sys.__stdout__


def apply_move(board, move):
    opp, me = list(board[0]), list(board[1])
    for f, t in zip(move[::2], move[1::2]):
        me[f - FIRST_POINT] -= 1
        if t > OFF_POINT:
            me[t - FIRST_POINT] += 1
            hit = BOARD_POINTS - t  # the opponent's index of our point t
            if opp[hit] == 1:
                opp[hit] = 0; opp[BOARD_POINTS] += 1
    return opp, me


def mover_value(opp, me, ec):
    """The value for the player who just moved (money: cubeless equity, 1point: P(win));
    the opponent is on roll."""
    p = gnubg.evaluate((tuple(me), tuple(opp)), ci, ec)
    if MONEY:
        return -(2 * p[P_WIN] - 1 + p[P_WIN_GAMMON] + p[P_WIN_BACKGAMMON]
                 - p[P_LOSE_GAMMON] - p[P_LOSE_BACKGAMMON])
    return 1.0 - p[P_WIN]


for line in sys.stdin:
    t = line.split()
    v = [int(x) for x in t[1:]]
    (plies, d1, d2), b = v[:HEADER], v[HEADER:]
    board = (tuple(b[:SIDE]), tuple(b[SIDE:BOARD]))
    ec = {'cubeful': 0, 'plies': plies, 'deterministic': 1, 'prune': 1, 'noise': 0.0}
    if t[0] == 'V':
        out.write('@@ %.5f\n' % mover_value(*board, ec))
        out.flush()
        continue
    gnubg.command('set dice %d %d' % (d1, d2))
    m = gnubg.findbestmove(board, ci, ec) or ()
    if t[0] == 'M':
        out.write('@@ ' + ' '.join(str(x) for x in m) + '\n')
    else:
        v_best = mover_value(*apply_move(board, m), ec)
        v_ours = mover_value(b[BOARD:BOARD + SIDE], b[BOARD + SIDE:], ec)
        out.write('@@ %d %.5f %.5f %s\n' % (gnubg.classifypos(board), v_best, v_ours, ' '.join(str(x) for x in m)))
    out.flush()
