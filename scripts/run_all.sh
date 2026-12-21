#!/usr/bin/env bash
# Whole pipeline: data -> synthetic training (2 generators x 3 seeds) -> calibration on val -> test evaluation.
# Needs a GPU for training (about 70 min per network) and several CPU cores for the evaluation grids.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/download_grain.py data
for s in 1 2 4; do
  python scripts/train.py --gen voronoi        --seed $s --out weights/voronoi_s$s.pt
  python scripts/train.py --gen metallographic --seed $s --out weights/metallographic_s$s.pt
done
python scripts/reproduce_316L.py --data data --weights weights --work work316 --workers "${WORKERS:-8}"
