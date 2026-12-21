"""Write example images of the two procedural generators with their boundary maps.

    python scripts/generate_samples.py out_dir --n 8 --seed 0"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gbr_unet.synth import make_metallographic, make_voronoi

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for name, gen in (("voronoi", make_voronoi), ("metallographic", make_metallographic)):
    rng = np.random.default_rng(a.seed)
    for i in range(a.n):
        img, lab = gen(size=256, rng=rng)
        cv2.imwrite(str(out / f"{name}_{i:02d}.png"), np.hstack([img, lab]))
print("written to", out)
