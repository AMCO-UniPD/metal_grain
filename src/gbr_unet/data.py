"""Loader of the public Grain 316L benchmark (Zenodo 10.5281/zenodo.22039777)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize


def _grain_root(path: str | Path) -> Path:
    p = Path(path)
    if (p / "Grain").is_dir():
        return p / "Grain"
    hits = sorted(p.rglob("Grain"))
    hits = [h for h in hits if (h / "val").is_dir() or (h / "test").is_dir()]
    if not hits:
        raise FileNotFoundError(f"no 'Grain/<split>/images' directory found under {p}")
    return hits[0]


def load_grain(path: str | Path, split: str, limit: int | None = None):
    """[(name, gray uint8, boundary skeleton bool)] for split in {train, val, test}; images sorted by name.
    The reference boundary is the skeleton of the annotated boundary pixels (mask == 0)."""
    root = _grain_root(path) / split
    out = []
    for f in sorted((root / "images").iterdir())[:limit]:
        cand = list((root / "masks").glob(f.stem + ".*"))
        if not cand:
            continue
        mask = np.array(Image.open(cand[0]))
        mask = mask[..., 0] if mask.ndim == 3 else mask
        out.append((f.stem, np.array(Image.open(f).convert("L"), dtype=np.uint8), skeletonize(mask == 0)))
    return out
