"""End-to-end reproduction of the 316L results of the paper (public Grain benchmark, Zenodo 10.5281/zenodo.22039777).

    python scripts/reproduce_316L.py --data /path/to/zenodo_download --weights weights --work work316

For each generator (voronoi, metallographic) and each of the three training seeds it
  1. runs the network on the 40 validation images for every input scale, with and without grey-level matching;
  2. computes |dG| and boundary F1 on a (t, m) grid; every seed takes its own best (t, m) on the validation images;
  3. chooses scale and matching with the calibration rule (gbr_unet.calibrate.choose_setting);
  4. measures the 165 test images at the chosen setting and reports the mean over images and over seeds.
Steps 2-4 are done twice: with the logit threshold fixed at t = 0, and with t calibrated.
Intermediate logits are cached in --work, so an interrupted run resumes. Nothing from the test set is used
to choose a setting. A GPU is used if available (inference is the slow part); the grids use --workers CPU processes."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gbr_unet import calibrate as C
from gbr_unet.data import load_grain
from gbr_unet.infer import predict_logits

SEEDS = (1, 2, 4)
MODES = {"fixed": [0], "calibrated": C.TS}      # logit thresholds searched in each comparison
FAMILIES = ("voronoi", "metallographic")
SCALES = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.75, 1.0, 2.0)


def _grid(args):
    lg_path, gt, seed, ts, ms = args
    lg = np.load(lg_path).astype(np.float32)          # logits are stored in float16
    return C.error_grid(lg, gt, seed, ts, ms)


def logits_for(work, fam, seed, scale, hm, split, images, ckpt, ref):
    d = work / "logits_resize_first" / f"{fam}_s{seed}_{scale:g}_{int(hm)}" / split
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, img, _ in images:
        f = d / f"{name}.npy"
        if not f.exists():
            np.save(f, predict_logits(img, ckpt, scale, ref if hm else None).astype(np.float16))
        paths.append(f)
    return paths


def grids(pool, paths, images, ts, ms):
    jobs = [(p, gt, k, ts, ms) for k, (p, (_, _, gt)) in enumerate(zip(paths, images))]   # line seed = image index
    R = list(pool.map(_grid, jobs, chunksize=2))
    return np.stack([r[0] for r in R]), np.stack([r[1] for r in R])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing Grain/{val,test}/{images,masks}")
    ap.add_argument("--weights", default="weights", help="folder with <family>_s<seed>.pt files")
    ap.add_argument("--work", default="work316")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--infer-only", action="store_true", help="only compute and cache the validation logits (GPU step), then exit")
    ap.add_argument("--scales", type=float, nargs="*", default=list(SCALES))
    a = ap.parse_args()
    work = Path(a.work); work.mkdir(exist_ok=True, parents=True)

    val, test = load_grain(a.data, "val"), load_grain(a.data, "test")
    print(len(val), "validation and", len(test), "test images", flush=True)
    ref = np.concatenate([im.ravel() for _, im, _ in val])       # grey-level reference: the validation images (no labels)
    if (len(val), len(test)) != (40, 165):
        raise ValueError("Expected 40 Grain validation images and 165 test images")
    out, scores = {}, {}
    with ProcessPoolExecutor(a.workers) as pool:
        for fam in FAMILIES:
            ck = {s: Path(a.weights) / f"{fam}_s{s}.pt" for s in SEEDS}
            cal = {mode: {} for mode in MODES}
            cells = {mode: {} for mode in MODES}
            for scale in a.scales:
                for hm in (False, True):
                    per_seed = {mode: [] for mode in MODES}
                    for s in SEEDS:
                        paths = logits_for(work, fam, s, scale, hm, "val", val, ck[s], ref)
                        if a.infer_only:
                            continue
                        dG, F1 = grids(pool, paths, val, C.TS, C.MS)
                        for mode, ts in MODES.items():
                            cols = [C.TS.index(t) for t in ts]
                            cell = C.best_cell(dG[:, cols])
                            if cell is None:
                                continue
                            i, j = cols[cell[0]], cell[1]
                            cells[mode][scale, hm, s] = (C.TS[i], C.MS[j])
                            per_seed[mode].append((np.abs(dG[:, i, j]).mean(), F1[:, i, j].mean()))
                    for mode in MODES:
                        if len(per_seed[mode]) == len(SEEDS):
                            cal[mode][scale, hm] = tuple(np.mean(per_seed[mode], 0))
                            print(f"{fam} {mode} scale {scale:g} matching {int(hm)}: calibration |dG| "
                                  f"{cal[mode][scale, hm][0]:.3f} F1 {cal[mode][scale, hm][1]:.3f}", flush=True)
            if a.infer_only:
                continue
            for mode in MODES:
                scale, hm = C.choose_setting(cal[mode])
                per_seed = []
                for s in SEEDS:
                    t, m = cells[mode][scale, hm, s]
                    paths = logits_for(work, fam, s, scale, hm, "test", test, ck[s], ref)
                    dG, F1 = grids(pool, paths, test, [t], [m])
                    per_seed.append(np.column_stack((np.abs(dG[:, 0, 0]), F1[:, 0, 0])))
                scores[mode, fam] = np.mean(per_seed, 0)          # (image, [|dG|, F1]), mean over seeds
                out[f"{fam}_{mode}"] = dict(scale=scale, matching=hm,
                                            tm_per_seed={s: cells[mode][scale, hm, s] for s in SEEDS},
                                            **summary(scores[mode, fam]))
    if a.infer_only:
        return
    for mode in MODES:                                            # same resampled images for both networks
        out[f"metallographic_minus_voronoi_{mode}"] = summary(scores[mode, "metallographic"] - scores[mode, "voronoi"])
    for key, r in out.items():
        print(f"{key}: |dG| {r['abs_dG']:+.3f} [{r['abs_dG_ci95'][0]:.3f}, {r['abs_dG_ci95'][1]:.3f}]  "
              f"F1 {r['F1']:+.3f} [{r['F1_ci95'][0]:.3f}, {r['F1_ci95'][1]:.3f}]")
    (work / "results_316L.json").write_text(json.dumps(out, indent=1, default=str))


def summary(x):
    """Mean over test images of (|dG|, F1), with a 95 % percentile bootstrap over images."""
    ix = np.random.default_rng(0).integers(len(x), size=(4000, len(x)))
    lo, hi = np.percentile(x[ix].mean(axis=1), [2.5, 97.5], axis=0)
    mean = x.mean(axis=0)
    return dict(abs_dG=float(mean[0]), abs_dG_ci95=[float(lo[0]), float(hi[0])],
                F1=float(mean[1]), F1_ci95=[float(lo[1]), float(hi[1])])


if __name__ == "__main__":
    main()
