"""Measure the ASTM E112 grain size of one micrograph.

    python scripts/measure_image.py image.png --weights weights/metallographic_s1.pt --um-per-px 0.5 --scale 0.35 --t 3.5 --m 30

(scale, t, m) must be calibrated on annotated images of the same material (see reproduce_316L.py)."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gbr_unet import measure as M
from gbr_unet.calibrate import filter_components
from gbr_unet.infer import predict_logits

ap = argparse.ArgumentParser()
ap.add_argument("image"); ap.add_argument("--weights", required=True)
ap.add_argument("--um-per-px", type=float, required=True)
ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--t", type=float, default=3.5); ap.add_argument("--m", type=int, default=30)
ap.add_argument("--lines", type=int, default=50); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--metal-mask", action="store_true", help="restrict test lines to the metal region (Otsu + morphology)")
a = ap.parse_args()

img = np.array(Image.open(a.image).convert("L"), dtype=np.uint8)
sk = skeletonize(predict_logits(img, a.weights, a.scale) > a.t)
sk = filter_components(sk, a.m)
mask = M.metal_mask(img) if a.metal_mask else None
rng = np.random.default_rng(a.seed)
field, cr, ln = M.measure_field(M.prep_binary(sk), rng, n_lines=a.lines, mask=mask)
r = M.summarize([field], [(cr, ln)], px_per_um=1 / a.um_per_px, rng=rng)
print(f"intercepts {r.n_intercepts:.0f} on {field.n_lines} lines; mean intercept {r.l_bar_um:.1f} um; G = {r.G:.2f} (+{r.G_ci95:.2f}); "
      f"%RA {100 * r.ci95_rel:.1f}; compliant: count {r.compliant_count}, accuracy {r.compliant_accuracy}")
