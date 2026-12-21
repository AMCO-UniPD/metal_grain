"""Train a GBR U-Net on procedurally generated micrographs only.

    python scripts/train.py --gen metallographic --seed 1 --out weights/metallographic_s1.pt
    python scripts/train.py --gen voronoi --seed 1 --out weights/voronoi_s1.pt

Defaults are those of the paper: 4000 steps, batch 16, 256x256 tiles, AdamW lr 2e-4, class-weighted BCE (weight capped
at 50) + Dice. A fresh sample stream is drawn every step, so there is no epoch and no validation split."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gbr_unet.model import UNetRegressor, dice_loss
from gbr_unet.synth import make_metallographic, make_voronoi

GEN = {"voronoi": make_voronoi, "metallographic": make_metallographic}


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, gen, size, seed):
        self.gen, self.size, self.seed = GEN[gen], size, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])
        while True:
            yield self.gen(size=self.size, rng=rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", choices=list(GEN), required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base_ch", type=int, default=48)
    ap.add_argument("--pwmax", type=float, default=50.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNetRegressor(base_ch=a.base_ch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    loader = iter(torch.utils.data.DataLoader(Stream(a.gen, a.size, a.seed), batch_size=a.batch, num_workers=a.workers,
                                              persistent_workers=a.workers > 0))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for step in range(a.steps):
        img, lab = next(loader)
        x = (img.float() / 127.5 - 1.0).unsqueeze(1).to(dev)
        y = (lab > 0).float().unsqueeze(1).to(dev)
        logits = model(x)
        pw = ((y.numel() - y.sum()) / y.sum().clamp(min=1)).clamp(max=a.pwmax)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw) + dice_loss(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 100 == 0:
            print(f"step {step + 1}/{a.steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"model": model.state_dict(), "step": a.steps, "args": {"base_ch": a.base_ch, "size": a.size, "gen": a.gen, "seed": a.seed}}, out)
    print("saved", out)


if __name__ == "__main__":
    main()
