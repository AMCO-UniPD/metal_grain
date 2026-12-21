"""Procedural micrograph generators (the only training data of the GBR U-Net).

make_voronoi        flat grains from a Voronoi tessellation + generic defects (double edges, broken segments,
                    scratches, blotches, pits, sensor noise, blur).
make_metallographic etched-steel look: slightly bent boundaries, annealing twins (not labelled), etch relief with one
                    light direction per image, surface texture, scratches, pits, noise, blur.

Both return (image uint8, boundary uint8 with 255 on boundaries) of shape (size, size).
Every parameter is drawn anew for each image from a fixed range."""
from __future__ import annotations

import cv2
import numpy as np


def _value_noise(shape: tuple[int, int], res: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth noise in [0, 1] via bicubic-upsampled random grid at `res` cells."""
    h, w = shape
    gh, gw = max(2, h // res + 2), max(2, w // res + 2)
    grid = rng.random((gh, gw)).astype(np.float32)
    up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(up, 0, 1)


def fractal_noise(shape: tuple[int, int], rng: np.random.Generator,
                   base_res: int = 64, octaves: int = 4, persistence: float = 0.5) -> np.ndarray:
    """Fractal (multi-octave) value noise, normalised to [0, 1]."""
    total = np.zeros(shape, dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    res = base_res
    for _ in range(octaves):
        total += amp * _value_noise(shape, max(2, res), rng)
        amp_sum += amp
        amp *= persistence
        res = max(2, res // 2)
    total /= amp_sum
    total -= total.min()
    total /= (total.max() + 1e-8)
    return total


def _voronoi_labels(shape: tuple[int, int], n_points: int, rng: np.random.Generator) -> np.ndarray:
    from scipy.spatial import cKDTree
    h, w = shape
    pts = rng.random((n_points, 2))
    px = pts[:, 0] * (w - 1)
    py = pts[:, 1] * (h - 1)
    tree = cKDTree(np.stack([px, py], axis=1))
    yy, xx = np.mgrid[0:h, 0:w]
    query = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float64)
    _, idx = tree.query(query, k=1)
    return idx.reshape(h, w).astype(np.int32)


def _boundary_mask(labels: np.ndarray) -> np.ndarray:
    h, w = labels.shape
    b = np.zeros((h, w), dtype=bool)
    b[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    b[1:, :] |= labels[1:, :] != labels[:-1, :]
    b[[0, -1], :] = False
    b[:, [0, -1]] = False
    return b


def render_dirty(labels: np.ndarray, boundary: np.ndarray,
                  rng: np.random.Generator, widths=(1, 2, 2, 3)) -> np.ndarray:
    """Raw-micrograph look for the Voronoi generator: per-grain grey level, dark boundaries (double edges, broken
    segments), scratches, blotches, pits, sensor noise and blur.

    `labels`: dense per-pixel region id; `boundary`: bool boundary mask at its final width."""
    size = labels.shape[0]
    # 1. per-grain base intensity + smooth intra-grain variation
    n_labels = int(labels.max()) + 1
    grain_intensity = rng.uniform(90, 200, size=n_labels).astype(np.float32)
    img = grain_intensity[labels]
    intra_noise = fractal_noise((size, size), rng, base_res=rng.integers(16, 48), octaves=3)
    img = img + (intra_noise - 0.5) * rng.uniform(5, 25)

    # 2. global brightness/contrast jitter (color/exposure variation across dataset)
    contrast = rng.uniform(0.8, 1.2)
    brightness = rng.uniform(-20, 20)
    img = img * contrast + brightness

    # 3. draw boundaries dark, with random per-sample opacity/thickness
    dirty_boundary = boundary.copy()
    b_width = int(rng.choice(list(widths)))
    if b_width > 1:
        dirty_boundary = cv2.dilate(dirty_boundary.astype(np.uint8),
                                     np.ones((b_width, b_width), np.uint8)).astype(bool)
    boundary_darkness = rng.uniform(40, 140)
    img[dirty_boundary] -= boundary_darkness

    # 4. double borders: offset copy of the boundary, partial opacity, random direction
    if rng.random() < 0.6:
        dx, dy = rng.integers(-4, 5), rng.integers(-4, 5)
        if dx != 0 or dy != 0:
            shifted = np.roll(np.roll(boundary, dy, axis=0), dx, axis=1)
            shifted[max(0, -dy):, :] &= True
            fade = rng.uniform(20, 90)
            img[shifted] -= fade

    # 5. broken edges: erase random small windows along the boundary
    if rng.random() < 0.8:
        ys, xs = np.where(boundary)
        n_breaks = rng.integers(1, max(2, len(ys) // 150 + 1))
        for _ in range(n_breaks):
            if len(ys) == 0:
                break
            idx = rng.integers(0, len(ys))
            cy, cx = ys[idx], xs[idx]
            r = rng.integers(3, 10)
            y0, y1 = max(0, cy - r), min(size, cy + r)
            x0, x1 = max(0, cx - r), min(size, cx + r)
            erase = rng.random((y1 - y0, x1 - x0)) < 0.7
            region = img[y0:y1, x0:x1]
            grain_fill = grain_intensity[labels[y0:y1, x0:x1]]
            region[erase] = grain_fill[erase] + rng.uniform(-5, 5)
            img[y0:y1, x0:x1] = region

    # 6. spurious lines (scratches) unrelated to grain structure
    n_lines = rng.integers(0, 4)
    for _ in range(n_lines):
        p1 = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        p2 = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        thickness = int(rng.integers(1, 3))
        # Kept lighter than real boundary_darkness (40-140) so scratches read as
        # surface artifacts, not as additional true grain edges.
        color = float(rng.uniform(-30, 55))
        line_img = np.zeros((size, size), dtype=np.float32)
        cv2.line(line_img, p1, p2, 1.0, thickness)
        img = img + line_img * color

    # 7. localized artifacts (blobs) via a fractal-noise mask
    if rng.random() < 0.7:
        art_mask = fractal_noise((size, size), rng, base_res=rng.integers(20, 80), octaves=3)
        thresh = rng.uniform(0.6, 0.85)
        sel = art_mask > thresh
        blob_delta = fractal_noise((size, size), rng, base_res=rng.integers(8, 24), octaves=2)
        sign = rng.choice([-1.0, 1.0])
        img[sel] += sign * (blob_delta[sel] - 0.5) * rng.uniform(60, 150)

    # 8. small dark speckle dots (pitting), scattered independent of grain structure
    n_dots = rng.integers(5, 40)
    for _ in range(n_dots):
        cx, cy = int(rng.integers(0, size)), int(rng.integers(0, size))
        r = int(rng.integers(1, 3))
        cv2.circle(img, (cx, cy), r, float(rng.uniform(-90, -30)), -1)

    # 9. sensor noise + optional defocus blur
    img = img + rng.normal(0, rng.uniform(3, 18), size=img.shape)
    if rng.random() < 0.7:
        k = int(rng.choice([3, 3, 5]))
        img = cv2.GaussianBlur(img, (k, k), rng.uniform(0.4, 1.4))

    dirty = np.clip(img, 0, 255).astype(np.uint8)
    return dirty


def make_voronoi(size: int = 256, mean_grain_px: float | None = None,
                 rng: np.random.Generator | None = None, widths=(1, 2, 2, 3)) -> tuple[np.ndarray, np.ndarray]:
    """Generate one (dirty_gray_u8, clean_boundary_u8) pair of shape (size, size).

    mean_grain_px: target grain diameter in px, sampled from [40, 200] if None.
    """
    rng = rng or np.random.default_rng()
    if mean_grain_px is None:
        mean_grain_px = rng.uniform(40, 200)

    area = size * size
    grain_area = mean_grain_px ** 2
    n_points = max(4, int(round(area / grain_area)))

    labels = _voronoi_labels((size, size), n_points, rng)
    boundary = _boundary_mask(labels)

    # label width is fixed; the rendered width and contrast vary
    boundary = cv2.dilate(boundary.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)

    clean = np.zeros((size, size), dtype=np.uint8)
    clean[boundary] = 255

    dirty = render_dirty(labels, boundary, rng, widths=widths)
    return dirty, clean


def _voronoi_labels_smooth(size, d, rng, curve=(0.03, 0.1), jag=(0.3, 1.6)):
    """Voronoi cells of mean size d evaluated on smoothly displaced coordinates: gently curved, slightly rough boundaries."""
    from scipy.spatial import cKDTree
    pad = int(d)
    n = max(4, int(round((size + 2 * pad) ** 2 / d ** 2)))
    tree = cKDTree(rng.random((n, 2)) * (size + 2 * pad) - pad)
    def noise(sigma, amp):
        z = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        return z / (z.std() + 1e-6) * amp
    big, rough = 0.35 * d, rng.uniform(*jag)
    amp = rng.uniform(*curve) * d
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    q = np.stack([(xx + noise(big, amp) + noise(3, rough)).ravel(), (yy + noise(big, amp) + noise(3, rough)).ravel()], 1)
    return tree.query(q, k=1)[1].reshape(size, size).astype(np.int32)


PARAMS = dict(curve=(0.03, 0.1), jag=(0.0, 0.15), d=(30, 130), twins=(0.15, 0.65), width=(1, 2, 2, 3, 4), scratch=0.6, pits=(3, 35), pit_r=(1, 4.5),
                  noise=(1, 9), blur=(0.3, 1.0))


def make_metallographic(size: int = 256, rng: np.random.Generator | None = None, sc: dict | None = None):
    """Etched austenitic alloy look: curved boundaries, one etch-relief light
    direction per image (dark flank / bright flank), annealing twins outlined like boundaries but unlabelled,
    weak grain-to-grain tone, polishing streaks, pits."""
    rng = rng or np.random.default_rng()
    P = {**PARAMS, **(sc or {})}
    d = float(np.exp(rng.uniform(np.log(P['d'][0]), np.log(P['d'][1]))))
    labels = _voronoi_labels_smooth(size, d, rng, P['curve'], P['jag'])
    edge = _boundary_mask(labels)
    boundary = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    clean = np.zeros((size, size), np.uint8); clean[boundary] = 255
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    jit = lambda amp, res: (fractal_noise((size, size), rng, base_res=res, octaves=2) - 0.5) * amp
    ju, jv = jit(rng.uniform(1, 5), 12), jit(rng.uniform(2, 14), 20)

    twin_edge = np.zeros((size, size), bool); twin_tone = np.zeros((size, size), np.float32)
    p_grain = rng.uniform(*P['twins'])
    for g in range(int(labels.max()) + 1):
        m = labels == g
        if m.sum() < 400 or rng.random() > p_grain: continue
        inner = np.flatnonzero(m); base = rng.uniform(0, np.pi)
        for _ in range(int(rng.choice([1, 1, 1, 2]))):
            a = base if rng.random() < 0.8 else base + rng.uniform(0.7, 2.4)
            u = xx * np.cos(a) + yy * np.sin(a) + ju; v = -xx * np.sin(a) + yy * np.cos(a) + jv
            c = u.flat[inner[rng.integers(len(inner))]]
            for _ in range(int(rng.choice([1, 1, 2, 2, 3]))):
                w = float(np.exp(rng.uniform(np.log(3), np.log(min(18, 0.35 * d)))))
                strip = m & (np.abs(u - c) <= w / 2)
                c += w + rng.uniform(2, 14)
                if strip.sum() < 25: continue
                lo, hi = v[strip].min(), v[strip].max(); L = hi - lo; kind = rng.random()
                if kind < 0.35: band = strip
                else:
                    ln = max(rng.uniform(0.15, 0.85) * L, 1.6 * w)
                    s0 = lo if kind < 0.55 else (hi - ln if kind < 0.75 else rng.uniform(lo, max(hi - ln, lo + 1)))
                    band = strip & (v >= s0) & (v <= s0 + ln)
                if band.sum() < 25: continue
                twin_tone[band] = rng.uniform(-25, 22) if rng.random() > 0.1 else rng.uniform(-70, -45)
                e = (cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0) & m
                if rng.random() < 0.15: e &= (u < c - w)           # only one flank etched
                twin_edge |= e

    # grooves: grain boundaries and twin flanks share the same appearance, with strength varying along the line
    wid = int(rng.choice(P['width']))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wid + 1, wid + 1))
    strength = np.clip(np.exp(jit(rng.uniform(0.4, 2.2), 18)), 0.25, 1.9).astype(np.float32)
    groove = cv2.dilate((edge | twin_edge).astype(np.uint8), ker).astype(np.float32)
    blobs = fractal_noise((size, size), rng, base_res=32, octaves=2) > 0.68       # locally over-etched, thicker
    groove = np.maximum(groove, cv2.dilate((edge & blobs).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wid + 4,) * 2)).astype(np.float32))
    soft = cv2.GaussianBlur(groove * strength, (0, 0), rng.uniform(0.6, 1.4))

    n = int(labels.max()) + 1
    img = (rng.uniform(140, 195) + rng.normal(0, rng.uniform(2, 9), n)).astype(np.float32)[labels]
    img += twin_tone + jit(rng.uniform(5, 30), 6)
    light = rng.uniform(0, 2 * np.pi); off = rng.uniform(1.5, 3.5)
    shift = np.float32([[1, 0, off * np.cos(light)], [0, 1, off * np.sin(light)]])
    moved = cv2.warpAffine(soft, shift, (size, size), borderMode=cv2.BORDER_REFLECT)
    img += rng.uniform(25, 85) * np.clip(moved - soft, 0, None)      # bright flank
    img -= rng.uniform(55, 120) * soft                                # dark groove
    def streaks(angle, length):
        z = rng.normal(0, 1, (size, size)).astype(np.float32)
        k = np.zeros((31, 31), np.float32); k[15, 15 - length // 2:15 + length // 2 + 1] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((15, 15), angle, 1), (31, 31)); z = cv2.filter2D(z, -1, k / k.sum())
        return (z - z.mean()) / (z.std() + 1e-6)
    bank = [streaks(a_, int(rng.integers(5, 15))) for a_ in np.linspace(0, 180, 6, endpoint=False) + rng.uniform(0, 30)]
    pick = rng.integers(len(bank), size=n); amp_g = rng.uniform(0, 8, n) * (rng.random(n) < 0.6)   # etch striations per grain
    for o in range(len(bank)):
        sel = pick[labels] == o
        img[sel] += bank[o][sel] * amp_g[labels][sel]
    mott = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), rng.uniform(1.0, 2.5))   # isotropic mottling
    img += mott / (mott.std() + 1e-6) * rng.uniform(1, 9)
    img += streaks(float(rng.uniform(0, 180)), 25) * rng.uniform(0, 3)                              # faint common polishing
    if rng.random() < P['scratch']:                                                                 # scratches: bright, shadowed, unlabelled
        base = rng.uniform(0, np.pi)
        scr = np.zeros((size, size), np.float32)
        for _ in range(int(rng.integers(1, 9))):
            ang_ = base + rng.normal(0, 0.06) if rng.random() < 0.75 else rng.uniform(0, np.pi)
            x0, y0 = rng.uniform(0, size, 2); ln = rng.uniform(30, 320); bend = rng.normal(0, 4)
            t = np.linspace(-0.5, 0.5, 20)
            pts = np.stack([x0 + t * ln * np.cos(ang_) - bend * (4 * t ** 2) * np.sin(ang_), y0 + t * ln * np.sin(ang_) + bend * (4 * t ** 2) * np.cos(ang_)], 1)
            cv2.polylines(scr, [pts.astype(np.int32)], False, float(rng.uniform(0.35, 1.0)), int(rng.choice([1, 1, 2, 3])), cv2.LINE_AA)
        scr = cv2.GaussianBlur(scr, (0, 0), 0.6) * np.clip(1 + jit(1.6, 24), 0.2, 1.6).astype(np.float32)
        shadow = cv2.warpAffine(scr, shift, (size, size))
        img += rng.uniform(25, 65) * scr - rng.uniform(15, 55) * np.clip(shadow - scr, 0, None)
    for _ in range(int(rng.integers(*P['pits']))):                      # pits / precipitates, irregular, same relief
        cx, cy = int(rng.integers(size)), int(rng.integers(size)); r = float(np.exp(rng.uniform(np.log(P['pit_r'][0]), np.log(P['pit_r'][1]))))
        axes = (max(int(round(r * rng.uniform(1, 1.8))), 1), max(int(round(r)), 1)); ang_ = float(rng.uniform(0, 180))
        cv2.ellipse(img, (int(cx + off * np.cos(light)), int(cy + off * np.sin(light))), axes, ang_, 0, 360, float(rng.uniform(185, 225)), -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy), axes, ang_, 0, 360, float(rng.uniform(15, 95)), -1, cv2.LINE_AA)
    img = img + rng.normal(0, rng.uniform(*P["noise"]), img.shape).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(*P["blur"]))
    img = (img - img.mean()) * rng.uniform(0.9, 1.35) + img.mean()
    return np.clip(img, 0, 255).astype(np.uint8), clean

