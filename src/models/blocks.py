"""Building blocks of the U-Net (Card 4): residual block with timestep injection,
downsampling and upsampling. unet.py assembles them into the network; the
cross-attention block of Card 6 will live here too.

Shapes: B = batch, C = channels, H x W = spatial size.
"""
import torch
from torch import nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    """Residual block with timestep injection (Ho et al. 2020, App. B; GroupNorm: Wu & He 2018).

        h   = Conv3x3(SiLU(GroupNorm(x)))                 c_in  -> c_out
        h   = h + Linear(SiLU(temb))[:, :, None, None]    one shift per channel, same at every pixel
        h   = Conv3x3(SiLU(GroupNorm(h)))                 c_out -> c_out
        out = shortcut(x) + h                             identity, or 1x1 conv if c_in != c_out

    The noise level enters as a per-channel shift between the two convs, so the same
    weights can behave differently at t = 10 (almost clean) and t = 900 (almost noise).

    c_in, c_out: input / output channels
    d_temb:      size of temb, the output of the U-Net's time MLP
    groups:      GroupNorm groups; must divide both c_in and c_out

    x: (B, c_in, H, W), temb: (B, d_temb)  ->  (B, c_out, H, W); H, W unchanged (padding=1)

    Parameters (check 5.2):
        2 c_in + (9 c_in c_out + c_out) + (d_temb c_out + c_out) + 2 c_out + (9 c_out^2 + c_out)
        + (c_in c_out + c_out) for the 1x1 shortcut when c_in != c_out
        ResBlock(64, 128) = 263,040
    """
    def __init__(self, c_in, c_out, d_temb=256, groups=32):
        super().__init__()
        # First half: normalise, activate, then a 3x3 conv that changes the channels c_in -> c_out.
        # GroupNorm normalises groups of channels within each image (no batch statistics): 2 c_in parameters.
        self.block_1 = nn.Sequential(nn.GroupNorm(groups, c_in),nn.SiLU(), 
                                     nn.Conv2d(c_in, c_out, kernel_size=3,
                                                stride=1,padding=1))
        # temb (B, d_temb) -> (B, c_out): one value per output channel. The SiLU is applied here,
        # which is why the U-Net's time MLP ends with a Linear and not a SiLU.
        self.temb_proj = nn.Sequential(nn.SiLU(), nn.Linear(d_temb, c_out))
        # Second half: same pattern, c_out -> c_out.
        self.block_2 = nn.Sequential(nn.GroupNorm(groups, c_out), nn.SiLU(), 
                                     nn.Conv2d(c_out, c_out, kernel_size=3,
                                               stride=1, padding=1))
        # Residual path: x needs c_out channels to be added to h. A 1x1 conv mixes channels
        # pixel by pixel (no spatial context); nn.Identity (0 parameters) when nothing needs fixing.
        self.shortcut = nn.Conv2d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

    def forward(self, x, temb):
        h = self.block_1(x)   # (B, c_out, H, W)
        e = self.temb_proj(temb)   # (B, c_out): one shift per channel
        h = h + e[:, :, None, None]   # e -> (B, c_out, 1, 1), broadcast over H and W
        h = self.block_2(h)   # (B, c_out, H, W)
        return self.shortcut(x) + h   # residual sum, (B, c_out, H, W)

class Downsample(nn.Module):
    """Halve the resolution with a learned stride-2 conv; channels unchanged.

    H_out = floor((H + 2*1 - 3) / 2) + 1 = H / 2 for even H   (32 -> 16 -> 8)
    padding=1 makes this exact: without it 32 -> 15, and the decoder's skips no longer line up.

    x: (B, c, H, W) -> (B, c, H/2, W/2)
    """
    def __init__(self, c):
        super().__init__()
        self.block = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.block(x)   # (B, c, H/2, W/2)


class Upsample(nn.Module):
    """Double the resolution: nearest-neighbour x2 (each pixel copied into a 2x2 block), then a 3x3 conv.

    Interpolate-then-conv instead of a transposed conv, which tends to leave checkerboard
    artifacts (Odena et al. 2016, Distill). F.interpolate has no weights, so only the conv
    is built in __init__.

    x: (B, c, H, W) -> (B, c, 2H, 2W)
    """
    def __init__(self, c):
        super().__init__()
        self.block = nn.Conv2d(c, c, kernel_size=3, padding=1)

    def forward(self, x):
        nearest_2 = F.interpolate(x, scale_factor=2, mode="nearest")   # (B, c, 2H, 2W): copies only
        return self.block(nearest_2)   # (B, c, 2H, 2W): the conv smooths the 2x2 blocks


