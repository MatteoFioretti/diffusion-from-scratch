import torch
from torch import nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, d_temb=256, groups=32):
        super().__init__()
        self.block_1 = nn.Sequential(nn.GroupNorm(groups, c_in),nn.SiLU(), 
                                     nn.Conv2d(c_in, c_out, kernel_size=3,
                                                stride=1,padding=1))
        self.temb_proj = nn.Sequential(nn.SiLU(), nn.Linear(d_temb, c_out))
        self.block_2 = nn.Sequential(nn.GroupNorm(groups, c_out), nn.SiLU(), 
                                     nn.Conv2d(c_out, c_out, kernel_size=3,
                                               stride=1, padding=1))
        self.shortcut = nn.Conv2d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

    def forward(self, x, temb):
        h = self.block_1(x)
        e = self.temb_proj(temb)
        h = h + e[:, :, None, None]
        h = self.block_2(h)
        return self.shortcut(x) + h

class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.block(x)


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Conv2d(c, c, kernel_size=3, padding=1)

    def forward(self, x):
        nearest_2 = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.block(nearest_2)


"""
Upsample(c): F.interpolate(x, scale_factor=2, mode="nearest"), 
then Conv2d(c, c, 3, padding=1). (B, c, H, W) → (B, c, 2H, 2W).
"""