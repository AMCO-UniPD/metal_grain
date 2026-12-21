"""Smoke tests: generators are deterministic and well-formed; the network runs on a non-tile-sized image."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from gbr_unet import gsat, synth
from gbr_unet.infer import tiled_logits
from gbr_unet.model import UNetRegressor


def test_generators_deterministic_and_well_formed():
    for gen in (synth.make_voronoi, synth.make_metallographic):
        a, la = gen(size=128, rng=np.random.default_rng(3)); b, lb = gen(size=128, rng=np.random.default_rng(3))
        assert a.dtype == np.uint8 and a.shape == (128, 128) and la.shape == (128, 128)
        assert np.array_equal(a, b) and np.array_equal(la, lb)
        assert set(np.unique(la)) <= {0, 255} and 0 < (la > 0).mean() < 0.5


def test_tiled_logits_shape_and_padding(tmp_path):
    ck = tmp_path / "m.pt"
    torch.save({"model": UNetRegressor(base_ch=8).state_dict(), "args": {"base_ch": 8}}, ck)
    for shape in ((300, 410), (100, 90)):                      # larger and smaller than a tile
        img = (np.random.default_rng(0).random(shape) * 255).astype(np.uint8)
        assert tiled_logits(img, ck).shape == shape


if __name__ == "__main__":
    import tempfile
    test_generators_deterministic_and_well_formed(); test_tiled_logits_shape_and_padding(Path(tempfile.mkdtemp())); print("ok")


def test_gsat_segmentation_finds_dark_lines():
    img = np.full((128, 128), 200, np.uint8)
    img[:, 62:65] = 40
    img[62:65, :] = 40
    sk = gsat.boundary_mask(gsat.preprocess(img), *gsat.DEFAULT)
    assert len(gsat.SETTINGS) == 14
    assert sk[:, 58:69].sum() > 100 and not sk[5:50, 5:50].any()
