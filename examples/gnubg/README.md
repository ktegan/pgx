# Comparing checkpoints with gnubg

Plays a checkpoint against [GNU Backgammon](https://www.gnu.org/software/gnubg/) (`gnubg` on
PATH) and has gnubg grade each network move.

The network learns all six outcome probabilities; `outcome_utilities` (Config in
`examples/alphazero/train.py`, `load_model(utilities=...)` in `eval.py`) turns them into the
value used to pick moves. gnubg plays and grades with the same scoring:

| `--scoring` | our utilities [W3 W2 W1 L1 L2 L3]  | gnubg context              | moves graded in |
|-------------|------------------------------------|----------------------------|-----------------|
| money       | MONEY_UTILITIES 3 2 1 -1 -2 -3     | cubeless money, Jacoby off | cubeless equity |
| 1point      | ONE_POINT_UTILITIES 1 1 1 -1 -1 -1 | 1-point match              | P(win)          |

Compare in money by default; run 1-point matches occasionally as a second view. There is no
doubling cube.

    examples/gnubg/compare.sh CHECKPOINT OUT_DIR               # money
    ONE_POINT=1 examples/gnubg/compare.sh CHECKPOINT OUT_DIR   # money and 1-point
    # env: GAMES=256 PLIES=2 SEED=0 WORKERS=4

For tracking training, the fixed-position benchmark is cheaper and less noisy than games:
every checkpoint moves in the same positions with the same dice, so differences are paired.

    examples/gnubg/position_bench.py build GRADES_TSV POSITIONS_TSV   # once, from a --grade-out file
    examples/gnubg/position_bench.py run CKPT POSITIONS_TSV OUT_TSV [--ref OTHER_OUT_TSV]

On a laptop (RTX 3070, 4 gnubg workers, 2-ply) 7,017 positions take about a minute per checkpoint,
with a paired standard error of about 4% of the loss per move.

- `position_bench.py`: the fixed-position benchmark.
- `gnubg_match.py`: the games and grading (`--scoring`, `--plies`, `--grade`, `--grade-out`).
- `worker.py`: runs inside gnubg (`gnubg -q -t -p worker.py`), answering move and grading
  requests; `GNUBG_SCORING` selects the scoring.
