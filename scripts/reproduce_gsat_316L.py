"""Reproduction of the GSAT segmentation row of the paper on the public Grain 316L benchmark. CPU only.

    python scripts/reproduce_gsat_316L.py --data /path/to/zenodo_download --work work316

Same protocol as reproduce_316L.py: input scale, grey-level matching, component cutoff m and, in the calibrated
comparison, the hysteresis thresholds are chosen on the 40 validation images; the 165 test images are measured once."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gbr_unet import calibrate as C
from gbr_unet import gsat as K
from gbr_unet.data import load_grain
from gbr_unet.infer import match_grey_levels
from reproduce_316L import SCALES, summary

MODES = {"fixed": [0], "calibrated": list(range(len(K.SETTINGS)))}    # indices into K.SETTINGS


def image_grid(args):
    """(signed dG, F1) of one image, arrays of shape (len(settings), len(C.MS))."""
    gray, gt, seed, scale, ref, settings = args
    cv2.setNumThreads(1)
    interpolation = cv2.INTER_AREA if scale <= 1 else cv2.INTER_CUBIC
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interpolation) if scale != 1 else gray
    if ref is not None:
        small = match_grey_levels(small, ref)
    z = K.preprocess(small)
    dG, F1 = [], []
    for low, high in settings:
        mask = K.boundary_mask(z, low, high).astype(np.uint8)
        mask = cv2.resize(mask, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        d, f = C.error_grid(mask.astype(np.float32), gt, seed, ts=[0.5])
        dG.append(d[0]); F1.append(f[0])
    return np.stack(dG), np.stack(F1)


def grids(pool, images, scale, ref, settings):
    jobs = [(gray, gt, k, scale, ref, settings) for k, (_, gray, gt) in enumerate(images)]   # line seed = image index
    R = list(pool.map(image_grid, jobs))
    return np.stack([r[0] for r in R]), np.stack([r[1] for r in R])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing Grain/{val,test}/{images,masks}")
    ap.add_argument("--work", default="work316")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scales", type=float, nargs="*", default=list(SCALES))
    a = ap.parse_args()
    work = Path(a.work); work.mkdir(exist_ok=True, parents=True)

    val, test = load_grain(a.data, "val"), load_grain(a.data, "test")
    if (len(val), len(test)) != (40, 165):
        raise ValueError("Expected 40 Grain validation images and 165 test images")
    ref = np.concatenate([im.ravel() for _, im, _ in val])
    table = {mode: {} for mode in MODES}
    cells = {mode: {} for mode in MODES}
    out = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for scale in a.scales:
            for hm in (False, True):
                dG, F1 = grids(pool, val, scale, ref if hm else None, K.SETTINGS)
                for mode, ids in MODES.items():
                    cell = C.best_cell(dG[:, ids])
                    if cell is None:
                        continue
                    i, j = ids[cell[0]], cell[1]
                    cells[mode][scale, hm] = (i, j)
                    table[mode][scale, hm] = (np.abs(dG[:, i, j]).mean(), F1[:, i, j].mean())
                    print(f"gsat {mode} scale {scale:g} matching {int(hm)}: calibration |dG| "
                          f"{table[mode][scale, hm][0]:.3f} F1 {table[mode][scale, hm][1]:.3f}", flush=True)
        for mode in MODES:
            scale, hm = C.choose_setting(table[mode])
            i, j = cells[mode][scale, hm]
            dG, F1 = grids(pool, test, scale, ref if hm else None, [K.SETTINGS[i]])
            d = np.abs(dG[:, 0, j])
            finite = np.isfinite(d)                       # the MAE covers the images with a finite estimate
            r = summary(np.column_stack((d[finite], F1[finite, 0, j])))
            r["F1"] = float(F1[:, 0, j].mean())           # F1 covers every image
            del r["F1_ci95"]
            out[f"gsat_{mode}"] = dict(scale=scale, matching=hm, thresholds=K.SETTINGS[i], m=C.MS[j],
                                            images_with_estimate=int(finite.sum()), **r)
    for key, r in out.items():
        print(f"{key}: |dG| {r['abs_dG']:.3f} [{r['abs_dG_ci95'][0]:.3f}, {r['abs_dG_ci95'][1]:.3f}]  "
              f"F1 {r['F1']:.3f}  ({r['images_with_estimate']}/165 images with an estimate)")
    (work / "results_gsat_316L.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
