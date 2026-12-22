#!/bin/bash
# Compare a checkpoint with gnubg: cubeless money games (Jacoby off), plus a 1-point
# match run when ONE_POINT=1.  Writes a log and per-move grades per scoring to OUT_DIR.
#   compare.sh CHECKPOINT OUT_DIR
#   env: GAMES (256) PLIES (2) SEED (0) WORKERS (4) ONE_POINT (0) PYTHON (.venv/bin/python)
set -e
[ $# -eq 2 ] || { echo "usage: $0 CHECKPOINT OUT_DIR" >&2; exit 2; }
CKPT=$(realpath "$1")
mkdir -p "$2"
OUT=$(realpath "$2")
cd "$(dirname "$0")/../.."
scorings="money"
[ "${ONE_POINT:-0}" = 1 ] && scorings="money 1point"
n=$(basename "$CKPT" .pkl)
for s in $scorings; do
  tag="${n}_${s}_${PLIES:-2}ply_seed${SEED:-0}"
  PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false "${PYTHON:-.venv/bin/python}" -u examples/gnubg/gnubg_match.py "$CKPT" \
    --scoring "$s" --games "${GAMES:-256}" --plies "${PLIES:-2}" --workers "${WORKERS:-4}" --seed "${SEED:-0}" \
    --grade --grade-out "$OUT/grades_$tag.tsv" > "$OUT/$tag.log" 2>&1
  echo "$tag: $(grep -m1 '^all ' "$OUT/$tag.log")"
  grep '^RESULT' "$OUT/$tag.log"
done
