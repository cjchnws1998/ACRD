#!/usr/bin/env bash
set -euo pipefail
# Run from repository root. Upstream source and public data are prepared separately.
: "${UPSTREAM:?}" "${ANCHOR:?}" "${TEXTZOOM:?}" "${EVALUATION:?}"
for seed in 0 1 2 3 4; do
 for method in plain_ft kd_only deg_only acrd; do
  out="runs/abinet/${method}/${seed}"
  python -B scripts/train.py --config configs/abinet.json --upstream "$UPSTREAM" --anchor "$ANCHOR" --train "$TEXTZOOM/train1" "$TEXTZOOM/train2" --seed "$seed" --method "$method" --output "$out"
  python -B scripts/interpolate.py --anchor "$ANCHOR" --student "$out/last.pt" --alpha .75 --output "$out/alpha075.pt"
  for version in last alpha075; do
   python -B scripts/evaluate.py --config configs/abinet.json --upstream "$UPSTREAM" --weights "$out/$version.pt" --datasets "$EVALUATION" --seed "$seed" --output "$out/$version.csv"
  done
 done
done
