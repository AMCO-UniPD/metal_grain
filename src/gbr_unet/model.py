"""GBR U-Net: grayscale tile in [-1, 1] -> boundary logit map (single forward pass)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class SelfAttention(nn.Module):
    def __init__(self, ch: int, num_heads: int = 4):
        super().__init__()
        self.norm = _group_norm(ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.num_heads = num_heads
        self.ch = ch

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        r = lambda t: t.reshape(b, self.num_heads, c // self.num_heads, h * w).transpose(-1, -2)
        out = F.scaled_dot_product_attention(r(q), r(k), r(v)).transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.op(F.interpolate(x, scale_factor=2, mode="nearest"))


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = _group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = _group_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNetRegressor(nn.Module):
    def __init__(self, base_ch: int = 48, ch_mults: tuple[int, ...] = (1, 2, 4, 8), in_ch: int = 1, out_ch: int = 1,
                 attn_resolutions: tuple[int, ...] = (2,)):
        super().__init__()
        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)
        chs = [base_ch * m for m in ch_mults]
        self.down_blocks, self.down_attn, self.downsamples = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        prev_ch = base_ch
        skip_chs = [base_ch]
        for i, ch in enumerate(chs):
            self.down_blocks.append(ResBlock(prev_ch, ch))
            self.down_attn.append(SelfAttention(ch) if i in attn_resolutions else nn.Identity())
            skip_chs.append(ch)
            prev_ch = ch
            self.downsamples.append(Downsample(ch) if i < len(chs) - 1 else nn.Identity())
        self.mid1 = ResBlock(prev_ch, prev_ch)
        self.mid_attn = SelfAttention(prev_ch)
        self.mid2 = ResBlock(prev_ch, prev_ch)
        self.up_blocks, self.up_attn, self.upsamples = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i, ch in reversed(list(enumerate(chs))):
            skip_ch = skip_chs.pop()
            self.up_blocks.append(ResBlock(prev_ch + skip_ch, ch))
            self.up_attn.append(SelfAttention(ch) if i in attn_resolutions else nn.Identity())
            prev_ch = ch
            self.upsamples.append(Upsample(ch) if i > 0 else nn.Identity())
        self.out_norm = _group_norm(prev_ch)
        self.out_conv = nn.Conv2d(prev_ch, out_ch, 3, padding=1)

    def forward(self, x):
        h = self.in_conv(x)
        skips = [h]
        for block, attn, down in zip(self.down_blocks, self.down_attn, self.downsamples):
            h = attn(block(h))
            skips.append(h)
            h = down(h)
        h = self.mid2(self.mid_attn(self.mid1(h)))
        for block, attn, up in zip(self.up_blocks, self.up_attn, self.upsamples):
            h = up(attn(block(torch.cat([h, skips.pop()], dim=1))))
        return self.out_conv(F.silu(self.out_norm(h)))


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3)) + eps
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return 1 - (num / den).mean()
