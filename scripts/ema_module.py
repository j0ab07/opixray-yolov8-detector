"""
Efficient Multi-Scale Attention (EMA) block.

From the paper:
  Ouyang et al. "Efficient Multi-Scale Attention Module with Cross-Spatial
  Learning", ICASSP 2023.

The layer structure and forward pass follow the authors' reference code:
  https://github.com/YOLOonMe/EMA-attention-module
Changes here: default factor 8 instead of 32, a divisibility check, and the
register() helper for Ultralytics.

How it works (roughly): the channel dim gets split into groups, each group
runs through two parallel paths (1x1 with height/width pooling, and 3x3
for local context), and the two paths are fused with cross-spatial matmuls.
The output has the same shape as the input so the block can drop in
anywhere along YOLO's feature pyramid.

register() makes the class visible to YOLO's YAML parser by name.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EMA(nn.Module):
    """
    Args:
        channels: input/output channel count (same in and out).
        factor:   number of groups to split channels into. Must divide channels
                  cleanly. Default 8.
    """

    def __init__(self, channels: int, factor: int = 8):
        super().__init__()
        assert channels % factor == 0, (
            f"EMA: channels ({channels}) must be divisible by factor ({factor})"
        )
        self.channels = channels
        self.groups = factor
        c_g = channels // factor

        self.softmax = nn.Softmax(dim=-1)
        self.agp = nn.AdaptiveAvgPool2d(1)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(c_g, c_g)
        self.conv1x1 = nn.Conv2d(c_g, c_g, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(c_g, c_g, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        # split channels into groups -> (b*g, c/g, h, w)
        gx = x.reshape(b * self.groups, -1, h, w)

        # 1x1 path: pool along H and W separately, then mix
        x_h = self.pool_h(gx)                              # (bg, c/g, h, 1)
        x_w = self.pool_w(gx).permute(0, 1, 3, 2)          # (bg, c/g, w, 1)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))    # (bg, c/g, h+w, 1)
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(gx * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())

        # 3x3 path: local context
        x2 = self.conv3x3(gx)

        # cross-spatial fusion: matmul-mix the two paths together
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, -1, h * w)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, -1, h * w)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(
            b * self.groups, 1, h, w
        )
        return (gx * weights.sigmoid()).reshape(b, c, h, w)


def register() -> None:
    """
    Tell Ultralytics' YAML parser about the EMA class so it can be
    referenced by name in an architecture yaml.

    parse_model looks up module names in the globals() of ultralytics.nn.tasks.
    Modules it doesn't know about fall through a branch that preserves the
    channel count - which is what EMA needs.
    """
    import ultralytics.nn.tasks as tasks
    tasks.EMA = EMA
