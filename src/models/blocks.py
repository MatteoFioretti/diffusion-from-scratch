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