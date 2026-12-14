"""Small 2D U-Net for MIP lesion segmentation.

GroupNorm instead of BatchNorm on purpose: BatchNorm running statistics are
client-specific and averaging them in FedAvg is a known failure mode (see FedBN).
"""
from __future__ import annotations

import math

import torch
from torch import nn


def _block(cin: int, cout: int) -> nn.Sequential:
    g = math.gcd(8, cout)  # GroupNorm needs channels divisible by groups
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(g, cout), nn.LeakyReLU(0.01, inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(g, cout), nn.LeakyReLU(0.01, inplace=True),
    )


class UNet2D(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 16, depth: int = 4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList()
        c = in_ch
        for ch in chs:
            self.down.append(_block(c, ch))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _block(chs[-1], chs[-1] * 2)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        c = chs[-1] * 2
        for ch in reversed(chs):
            self.up.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.dec.append(_block(ch * 2, ch))
            c = ch
        self.head = nn.Conv2d(c, out_ch, 1)
        # Prior-probability bias init (RetinaNet trick): lesions are ~0.3% of MIP pixels, so starting the
        # output at p~0.01 stops the BCE term from spending the first epochs learning "predict background".
        nn.init.constant_(self.head.bias, -4.6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for blk in self.down:
            x = blk(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], dim=1))
        return self.head(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
