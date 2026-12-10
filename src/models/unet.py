import torch
from torch import nn
from src.models.blocks import ResBlock, Downsample, Upsample
from src.models.embeddings import timestep_embedding

class UNet(nn.Module):
    def __init__(self, base=64, mults=(1,2,2), d_temb=256, groups=32):
        super().__init__()
        self.base = base
        self.time_mlp = nn.Sequential(nn.Linear(base, d_temb), nn.SiLU(), nn.Linear(d_temb, d_temb))
        self.in_conv = nn.Conv2d(1, base, kernel_size=3, stride=1, padding=1)
        chs = [base*m for m in mults]
        
        # Encoder
        c = base
        self.down_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, c_out in enumerate(chs):
            self.down_blocks.append(nn.ModuleList([ResBlock(c, c_out, d_temb=d_temb, groups=groups), ResBlock(c_out, c_out, d_temb=d_temb, groups=groups)]))
            c = c_out
            is_last = (i == len(chs) - 1)
            if not is_last:
                self.downs.append(Downsample(c))
            else:
                self.downs.append(nn.Identity())

        # Bottleneck
        self.mid = nn.ModuleList([ResBlock(c,c, d_temb=d_temb, groups=groups), ResBlock(c,c, d_temb=d_temb, groups=groups)])

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i, c_out in reversed(list(enumerate(chs))):
            self.up_blocks.append(nn.ModuleList([ResBlock(c + c_out, c_out, d_temb=d_temb, groups=groups), ResBlock(c_out, c_out, d_temb=d_temb, groups=groups)]))
            c = c_out
            is_first = i == 0
            if not is_first:
                self.ups.append(Upsample(c))
            else: 
                self.ups.append(nn.Identity())

        self.out = nn.Sequential(nn.GroupNorm(groups, c), nn.SiLU(), nn.Conv2d(c, 1, kernel_size=3, padding=1))

    def forward(self, x, t):
        temb = self.time_mlp(timestep_embedding(t, self.base))
        h = self.in_conv(x)
        # Encoder
        skips = []
        for pair, down in zip(self.down_blocks, self.downs):
            for module in pair:
                h = module(h, temb)
            skips.append(h)
            h = down(h)

        # bottleneck
        for module in self.mid:
            h = module(h, temb)

        # Decoder
        for pair, up in zip(self.up_blocks, self.ups):
            h = torch.cat([h, skips.pop()], dim=1)
            for module in pair:
                h = module(h, temb)
            h = up(h)

        return self.out(h)
            

