"""Per-image error grids and the calibration rule.

For every image and every (t, m) pair (logit threshold, component cutoff in px) we skeletonise the thresholded
logits, count crossings on the same random test lines used for the reference, and store |dG| and the boundary F1.
Calibration (scale, optional grey-level matching, t, m):
  * for each setting the (t, m) pair with the lowest mean |dG| on the calibration images is taken;
  * among the scales whose F1 is within 0.05 of the best F1, the one with the lowest |dG| is chosen
    (the F1 condition excludes settings whose errors only cancel);
  * grey-level matching is used only if it lowers the calibration |dG| by more than 0.02."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

from . import measure as M

TS = [-4, -3, -2, -1, 0, 1, 2, 3, 3.5, 4, 5, 6, 7, 8]      # logit thresholds
MS = [0, 10, 20, 30, 40, 60, 100]                          # minimum skeleton component (px)
N_LINES = 1000
BORDER = 4                                                 # px removed on every side (the annotation marks the frame)


def filter_components(skeleton, cutoff):
    """Keep 8-connected components with strictly more than cutoff pixels."""
    if cutoff == 0:
        return skeleton
    _, labels = cv2.connectedComponents(skeleton.astype(np.uint8), connectivity=8)
    keep = np.bincount(labels.ravel()) > cutoff
    keep[0] = False
    return keep[labels]


def error_grid(logits: np.ndarray, gt_skeleton: np.ndarray, seed: int, ts=TS, ms=MS, border: int = BORDER):
    """(|dG| signed, F1) arrays of shape (len(ts), len(ms)) for one image. Same lines for reference and prediction."""
    crop = (lambda a: a[border:-border, border:-border]) if border else (lambda a: a)
    gt = crop(gt_skeleton)
    lines = M.sample_lines(gt.shape, N_LINES, np.random.default_rng(seed), min_len=0.3 * min(gt.shape))
    Lg = M.pooled_intercept(*M.line_counts(M.prep_binary(gt), lines))
    dG = np.full((len(ts), len(ms)), np.nan); F1 = np.zeros((len(ts), len(ms)))
    for i, t in enumerate(ts):
        base = skeletonize(logits > t)
        for j, m in enumerate(ms):
            sk = crop(filter_components(base, m))
            L = M.pooled_intercept(*M.line_counts(M.prep_binary(sk), lines))
            dG[i, j] = M.delta_G(L, Lg) if np.isfinite(L) and np.isfinite(Lg) else np.nan
            F1[i, j] = M.boundary_f1(sk, gt)
    return dG, F1


def best_cell(dG: np.ndarray):
    """dG: (n_images, n_t, n_m) -> index (i, j) with the lowest mean |dG|."""
    m = np.mean(np.abs(dG), 0)
    m[~np.isfinite(m)] = np.nan
    if not np.isfinite(m).any():
        return None
    return np.unravel_index(np.nanargmin(m), m.shape)


def choose_setting(table: dict, f1_slack: float = 0.05, hm_gain: float = 0.02):
    """table[(scale, matching)] = (mean |dG|, mean F1) on the calibration images, each at its best (t, m).
    Returns the chosen (scale, matching)."""
    def pick(hm):
        rows = {k: v for k, v in table.items() if k[1] == hm}
        if not rows:
            return None
        top = max(v[1] for v in rows.values())
        return min((k for k, v in rows.items() if v[1] >= top - f1_slack), key=lambda k: rows[k][0])
    a, b = pick(False), pick(True)
    if a is None:
        if b is None:
            raise ValueError("No setting gives finite estimates on all validation images")
        return b
    if b is not None and table[b][0] < table[a][0] - hm_gain:
        return b
    return a
