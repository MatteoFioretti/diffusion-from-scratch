"""U-Net noise predictor eps_theta(x_t, t) for 32x32 single-channel images (Card 4).

Replaces MLPDenoiser in the same role: trained with L_simple (Algorithm 1), called by the
sampler (Algorithm 2). Unlike the MLP it keeps the image layout. The encoder halves the
resolution and widens the channels (context), the decoder restores the resolution, and one
skip connection per level carries fine detail across. Scaled down from Ho et al. 2020,
App. B: 3 levels instead of 4, base 64 instead of 128, no dropout, no self-attention.

Default configuration (base=64, mults=(1, 2, 2)):

    level        resolution   channels   skip saved
    1            32 x 32       64         S1
    2            16 x 16      128         S2
    3             8 x  8      128         S3
    bottleneck    8 x  8      128
    decoder input channels after each concat: 256 (8x8), 256 (16x16), 192 (32x32)

4,593,473 parameters (check 5.1, equal to the hand count).
"""
import torch
from torch import nn
from src.models.blocks import ResBlock, Downsample, Upsample
from src.models.embeddings import timestep_embedding

class UNet(nn.Module):
    """eps_theta(x_t, t): predicts the noise that was added to x_t, one value per pixel.

    base:   channels after the input conv (C); also the size of the sinusoidal t embedding
    mults:  one multiplier per resolution level; level i has base * mults[i] channels,
            and len(mults) levels means len(mults) - 1 downsamplings
    d_temb: size of temb, the time-MLP output that every ResBlock receives
    groups: GroupNorm groups; must divide every channel count (64, 128, 192, 256 here)

    x: (B, 1, H, W) float32, H and W divisible by 2 ** (len(mults) - 1) (MNIST padded to 32)
    t: (B,) int64 timesteps in 1..T
    returns eps_hat: (B, 1, H, W)
    """
    def __init__(self, base=64, mults=(1,2,2), d_temb=256, groups=32):
        super().__init__()
        # Kept for forward(): size of the sinusoidal embedding.
        self.base = base
        # Time branch: sinusoidal code (B, base) -> (B, d_temb), computed once per forward and
        # shared by every ResBlock. It ends with a Linear because each ResBlock applies its own SiLU.
        self.time_mlp = nn.Sequential(nn.Linear(base, d_temb), nn.SiLU(), nn.Linear(d_temb, d_temb))
        # 1 grey channel -> base channels (the first ResBlock's GroupNorm needs at least `groups` channels).
        self.in_conv = nn.Conv2d(1, base, kernel_size=3, stride=1, padding=1)
        # Output channels of each level, e.g. [64, 128, 128].
        chs = [base*m for m in mults]
        
        # Encoder
        # c = channels flowing in right now; updated after every level so each block gets the right c_in.
        c = base
        # nn.ModuleList, not a Python list: otherwise .parameters(), .to(device) and state_dict() miss them.
        self.down_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, c_out in enumerate(chs):
            # Two ResBlocks per level; the first one changes the channels.
            self.down_blocks.append(nn.ModuleList([ResBlock(c, c_out, d_temb=d_temb, groups=groups), ResBlock(c_out, c_out, d_temb=d_temb, groups=groups)]))
            c = c_out
            # No downsampling after the last level: it already feeds the bottleneck at the lowest resolution.
            is_last = (i == len(chs) - 1)
            if not is_last:
                self.downs.append(Downsample(c))
            else:
                self.downs.append(nn.Identity())

        # Bottleneck
        # Two ResBlocks at the lowest resolution (8x8), where the receptive field covers the whole image.
        self.mid = nn.ModuleList([ResBlock(c,c, d_temb=d_temb, groups=groups), ResBlock(c,c, d_temb=d_temb, groups=groups)])

        # Decoder
        # Levels in reverse order. The first ResBlock of each level takes c + c_out channels:
        # the decoder features plus the skip saved by the encoder level at the same resolution.
        self.up_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i, c_out in reversed(list(enumerate(chs))):
            self.up_blocks.append(nn.ModuleList([ResBlock(c + c_out, c_out, d_temb=d_temb, groups=groups), ResBlock(c_out, c_out, d_temb=d_temb, groups=groups)]))
            c = c_out
            # No upsampling after the top level: it is already at full resolution.
            is_first = i == 0
            if not is_first:
                self.ups.append(Upsample(c))
            else: 
                self.ups.append(nn.Identity())

        # Output head: GroupNorm, SiLU, 3x3 conv back to 1 channel, the predicted noise.
        self.out = nn.Sequential(nn.GroupNorm(groups, c), nn.SiLU(), nn.Conv2d(c, 1, kernel_size=3, padding=1))
        
        # Zero-init the last conv: eps_hat = 0 for every input at the start, so the initial loss is
        # E[eps^2] = Var(eps) = 1 (check 5.3), as in MLPDenoiser.
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        temb = self.time_mlp(timestep_embedding(t, self.base))   # (B, d_temb)
        h = self.in_conv(x)   # (B, base, H, W)
        # Encoder
        # One saved tensor per level, taken BEFORE downsampling so it matches the decoder level.
        skips = []
        for pair, down in zip(self.down_blocks, self.downs):
            for module in pair:
                h = module(h, temb)
            skips.append(h)   # S1, S2, S3
            h = down(h)   # halves H, W (Identity at the last level)

        # bottleneck
        for module in self.mid:
            h = module(h, temb)

        # Decoder
        for pair, up in zip(self.up_blocks, self.ups):
            h = torch.cat([h, skips.pop()], dim=1)   # pop() gives S3, then S2, then S1; concat on channels
            for module in pair:
                h = module(h, temb)
            h = up(h)   # doubles H, W (Identity at the top level)

        return self.out(h)   # (B, 1, H, W)
            

