"""Strip a training checkpoint to the weights needed for inference: python scripts/export_weights.py in.pt out.pt"""
import sys
import torch

s = torch.load(sys.argv[1], map_location="cpu")
a = s.get("args", {})
torch.save({"model": s["model"], "args": {"base_ch": a.get("base_ch", 48), "size": a.get("size", 256)}}, sys.argv[2])
