"""Tiled inference: Hann-blended 256-px tiles at 50 % overlap, optional input rescaling and grey-level matching."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .model import UNetRegressor

_CACHE: dict = {}
TILE = 256


def load_model(ckpt: str | Path, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (str(ckpt), device)
    if key not in _CACHE:
        state = torch.load(ckpt, map_location=device)
        model = UNetRegressor(base_ch=state.get("args", {}).get("base_ch", 48)).to(device)
        model.load_state_dict(state["model"])
        _CACHE[key] = (model.eval(), device)
    return _CACHE[key]


def _starts(n: int, tile: int, stride: int):
    return sorted(set(list(range(0, max(n - tile, 0), stride)) + [max(n - tile, 0)]))


def tiled_logits(gray_u8: np.ndarray, ckpt: str | Path, tile: int = TILE) -> np.ndarray:
    """Boundary logits (float32, same shape as the image). Images smaller than a tile are reflect-padded."""
    model, device = load_model(ckpt)
    h0, w0 = gray_u8.shape
    ph, pw = max(tile - h0, 0), max(tile - w0, 0)
    img = cv2.copyMakeBorder(gray_u8, 0, ph, 0, pw, cv2.BORDER_REFLECT) if ph or pw else gray_u8
    h, w = img.shape
    stride = tile // 2
    win1 = np.hanning(tile); win1[win1 < 1e-3] = 1e-3
    win = np.outer(win1, win1).astype(np.float32)
    acc = np.zeros((h, w), np.float32); wsum = np.zeros((h, w), np.float32)
    for r0 in _starts(h, tile, stride):
        for c0 in _starts(w, tile, stride):
            t = img[r0:r0 + tile, c0:c0 + tile]
            x = torch.from_numpy(t).float().to(device) / 127.5 - 1.0
            with torch.no_grad():
                out = model(x[None, None])[0, 0].cpu().numpy()
            acc[r0:r0 + tile, c0:c0 + tile] += out * win
            wsum[r0:r0 + tile, c0:c0 + tile] += win
    wsum[wsum == 0] = 1.0
    return (acc / wsum)[:h0, :w0]


def match_grey_levels(gray_u8: np.ndarray, reference_u8: np.ndarray) -> np.ndarray:
    """Histogram matching of the input grey levels to a reference set of images (images only, no annotation)."""
    from skimage.exposure import match_histograms
    return match_histograms(gray_u8.ravel()[:, None], reference_u8.ravel()[:, None]).reshape(gray_u8.shape).round().astype(np.uint8)


def predict_logits(gray_u8: np.ndarray, ckpt, scale: float = 1.0, reference_u8: np.ndarray | None = None) -> np.ndarray:
    """Full inference: resize by `scale`, optional grey-level matching, tiled network, logits resized back."""
    small = cv2.resize(gray_u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else gray_u8
    if reference_u8 is not None:
        small = match_grey_levels(small, reference_u8)
    lg = tiled_logits(np.ascontiguousarray(small), ckpt)
    if scale != 1:
        lg = cv2.resize(lg, (gray_u8.shape[1], gray_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
    return lg
