"""Grain-size measurement: random test lines, pooled intercept, ASTM E112 number G, confidence interval, metal mask,
and the boundary F1 used for evaluation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import skimage.draw as skdraw
from scipy.ndimage import distance_transform_edt as edt
from skimage import filters as sfilt, morphology as morph

G_SLOPE = -6.643856   # G = G_SLOPE * log10(l_mm) - 3.288
G_OFFSET = -3.288


def sample_lines(shape: tuple[int, int], n: int, rng: np.random.Generator,
                 min_len: float = 150.0) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """n random full-chord lines (uniform centre, uniform angle) clipped to the image.
    Returns [(rows, cols, length_px)]."""
    h, w = shape
    out = []
    diag = float(np.hypot(h, w))
    while len(out) < n:
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        th = rng.uniform(0, np.pi)
        dy, dx = np.sin(th), np.cos(th)
        # clip the infinite line to the image rectangle via parametric t range
        ts = []
        for t_lo, t_hi, (c0, d, lim) in (
            (-diag, diag, (cy, dy, h - 1)), (-diag, diag, (cx, dx, w - 1))):
            if abs(d) < 1e-9:
                if not (0 <= c0 <= lim):
                    ts = None
                    break
                continue
            a, b = (0 - c0) / d, (lim - c0) / d
            ts.append((min(a, b), max(a, b)))
        if ts is None:
            continue
        lo = max([-diag] + [t[0] for t in ts])
        hi = min([diag] + [t[1] for t in ts])
        if hi - lo < min_len:
            continue
        r, c = skdraw.line(int(round(cy + lo * dy)), int(round(cx + lo * dx)),
                           int(round(cy + hi * dy)), int(round(cx + hi * dx)))
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        out.append((r[ok], c[ok], hi - lo))
    return out


def prep_binary(b: np.ndarray) -> np.ndarray:
    """3x3 dilation so 8-connected skeleton boundaries cannot be slipped through
    diagonally by a Bresenham line. Applied identically to prediction and GT."""
    return cv2.dilate((b > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def line_counts(binary: np.ndarray, lines) -> tuple[np.ndarray, np.ndarray]:
    """Per-line (intercepts, length), with the end rule of `line_intercepts`."""
    cr = np.array([line_intercepts(binary, r, c) for r, c, _ in lines], float)
    ln = np.array([L for *_, L in lines], float)
    return cr, ln


def pooled_intercept(cr: np.ndarray, ln: np.ndarray) -> float:
    """E112 pooled mean lineal intercept: total test-line length / total crossings."""
    n = cr.sum()
    return float(ln.sum() / n) if n > 0 else float("nan")


def delta_G(L_est: float, L_ref: float) -> float:
    """ASTM-G error implied by a mean-intercept ratio (pixel scale cancels)."""
    return G_SLOPE * np.log10(L_est / L_ref)


def g_number(l_bar_um: float) -> float:
    return G_SLOPE * math.log10(l_bar_um / 1000.0) + G_OFFSET


def line_intercepts(binary: np.ndarray, rows: np.ndarray, cols: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Intercept count along one digitised line. `binary` = boundary map (already dilated, see prep_binary).
    A boundary run = 1 intercept; a run touching a line end counts 0.5 (end rule). Only samples with valid=True are used."""
    v = binary[rows, cols].astype(np.int8)
    if valid is not None:
        v = v[valid[rows, cols]]
    if len(v) < 2:
        return 0.0
    runs = np.count_nonzero(np.diff(v) == 1) + (1 if v[0] == 1 else 0)
    n = float(runs)
    if v[0] == 1:
        n -= 0.5
    if v[-1] == 1:
        n -= 0.5
    return n


@dataclass
class FieldResult:
    length_px: float
    n_intercepts: float
    n_lines: int
    l_bar_px: float = float("nan")


def measure_field(binary: np.ndarray, rng: np.random.Generator, n_lines: int = 50, mask: np.ndarray | None = None,
                  min_len: float = 100.0, lines: list | None = None) -> tuple[FieldResult, np.ndarray, np.ndarray]:
    """Random test lines (uniform centre, uniform angle). Returns the field result and per-line (crossings, length)."""
    lines = lines if lines is not None else sample_lines(binary.shape, n_lines, rng, min_len=min_len)
    cr, ln = [], []
    for r, c, L in lines:
        if mask is not None:
            ok = mask[r, c]
            if ok.sum() < 30:
                continue
            ln.append(L * ok.sum() / len(r))
        else:
            ln.append(L)
        cr.append(line_intercepts(binary, r, c, mask))
    cr, ln = np.array(cr), np.array(ln)
    tot = cr.sum()
    return FieldResult(float(ln.sum()), float(tot), len(cr), float(ln.sum() / tot) if tot > 0 else float("nan")), cr, ln


@dataclass
class E112Result:
    l_bar_px: float
    l_bar_um: float | None
    G: float | None
    ci95_rel: float            # relative CI half-width of l_bar (0.1 = 10 %)
    G_ci95: float              # half-width on G
    n_intercepts: float
    n_fields: int
    compliant_count: bool      # >= 50 intercepts
    compliant_accuracy: bool   # %RA <= 10
    notes: list = field(default_factory=list)


def summarize(fields: list[FieldResult], per_line: list[tuple[np.ndarray, np.ndarray]] | None = None,
              px_per_um: float | None = None, n_boot: int = 500, rng: np.random.Generator | None = None) -> E112Result:
    tot_len = sum(f.length_px for f in fields); tot_n = sum(f.n_intercepts for f in fields)
    l_bar = tot_len / tot_n if tot_n > 0 else float("nan")
    notes = []
    if len(fields) >= 2:
        from scipy import stats
        ls = np.array([f.l_bar_px for f in fields if np.isfinite(f.l_bar_px)])
        n = len(ls)
        ci_abs = float(stats.t.ppf(0.975, n - 1) * ls.std(ddof=1) / math.sqrt(n)) if n >= 2 else float("nan")
        rel = ci_abs / l_bar
        notes.append(f"t-CI over {n} fields")
    else:  # bootstrap over lines
        rng = rng or np.random.default_rng(0)
        cr, ln = per_line[0]
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(cr), len(cr)); s = cr[i].sum()
            bs.append(ln[i].sum() / s if s > 0 else np.nan)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]); rel = float((hi - lo) / 2 / l_bar)
        notes.append("line-bootstrap CI (single field)")
    G = g_number(l_bar / px_per_um) if px_per_um else None
    # G = -6.64*log10(l): relative CI r on l maps to an ASYMMETRIC interval on G; store the wider (lower-l, higher-G) side
    # so that the reported half-width is conservative:  G(l(1-r)) - G(l) = -6.64*log10(1-r)
    g_ci = float(G_SLOPE * math.log10(max(1 - rel, 1e-3))) if np.isfinite(rel) else float("nan")
    return E112Result(l_bar, l_bar / px_per_um if px_per_um else None, G, rel, g_ci, tot_n, len(fields),
                      tot_n >= 50, bool(np.isfinite(rel) and rel <= 0.10), notes)


def metal_mask(img_gray: np.ndarray, close_r: int = 30, open_r: int = 15) -> np.ndarray:
    """Boolean mask: True = metal conductor, False = substrate.

    Assumes that the metal is brighter than the substrate and forms one contiguous region:
    Otsu threshold, closing (radius close_r), opening (radius open_r), largest connected component.
    """
    thresh = sfilt.threshold_otsu(img_gray)
    mask = img_gray > thresh

    mask = morph.closing(mask, morph.disk(close_r))
    mask = morph.opening(mask, morph.disk(open_r))

    labeled = morph.label(mask)
    if labeled.max() == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # ignore background
    largest = int(np.argmax(counts))
    return labeled == largest


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol: float = 3.0) -> float:
    """Boundary F1 with a distance tolerance in pixels (precision and recall of boundary pixels within `tol` of the other map)."""
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0
    dp, dg = edt(~pred), edt(~gt)
    prec = (dg[pred] <= tol).mean(); rec = (dp[gt] <= tol).mean()
    return float(2 * prec * rec / max(prec + rec, 1e-9))
