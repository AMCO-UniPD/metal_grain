"""Segmentation baseline of the NIST Grain Size Analysis Tools (GSAT), optical-etched example.

Re-implementation with scikit-image of the steps and parameters of
`ex_segmentation/optical_etched/batch_segment_single_image.py` in https://github.com/usnistgov/grain-size-analysis-tools
(commit 850374d): inversion, non-local means, unsharp mask, hysteresis threshold, closing, removal of small holes and
small objects. The National Institute of Standards and Technology is the source of the original software.

GSAT's own measurement (mean segment length between boundary pixels) is not used: the paper measures these masks,
after thinning, with the same E112 intercept count as every other method.

The two hysteresis thresholds play the role of the network's logit threshold: they are either fixed at DEFAULT or
chosen among SETTINGS on the calibration images."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import filters, morphology, restoration
from skimage.util import img_as_float, img_as_ubyte, invert

DEFAULT = (128, 200)
# DEFAULT first: it wins ties during calibration
SETTINGS = [DEFAULT] + sorted({(low, low + gap) for low in range(80, 177, 16) for gap in (40, 72)} - {DEFAULT})


def preprocess(gray_u8: np.ndarray) -> np.ndarray:
    """Inversion (boundaries become bright), non-local means and unsharp mask. Returns uint8."""
    img = img_as_ubyte(invert(gray_u8))
    sigma = restoration.estimate_sigma(img_as_float(img), average_sigmas=True, channel_axis=None)
    img = restoration.denoise_nl_means(img, h=0.04, sigma=sigma, fast_mode=True, patch_size=5, patch_distance=7,
                                       channel_axis=None)
    img = filters.unsharp_mask(img_as_ubyte(img), radius=2, amount=0.3, channel_axis=None)
    return img_as_ubyte(img)


def _at_most(binary: np.ndarray, size: int) -> np.ndarray:
    """Pixels of the 4-connected components with at most `size` pixels (independent of the scikit-image version)."""
    labels, _ = ndimage.label(binary)
    small = np.bincount(labels.ravel()) <= size
    small[0] = False
    return small[labels]


def boundary_mask(preprocessed: np.ndarray, low: int, high: int) -> np.ndarray:
    """Hysteresis threshold, closing, removal of small holes and small objects. Returns a bool mask (not thinned)."""
    binary = filters.apply_hysteresis_threshold(preprocessed, low, high)
    binary = morphology.closing(binary, morphology.disk(1))
    binary = binary | _at_most(~binary, 4)                 # small holes
    return binary & ~_at_most(binary, 64)                  # small objects
