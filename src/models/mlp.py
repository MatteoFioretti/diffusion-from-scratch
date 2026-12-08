import torch
from torch import nn

from src.models.embeddings import timestep_embedding

class MLPDenoiser(nn.Module):
    """Noise predictor eps_theta(x_t, t) for 2D points.

    x: (B, 2) noisy points, t: (B,) integer timesteps  ->  eps_hat: (B, 2)
    """
    def __init__(self, d_emb=32, hidden=128):
        super().__init__()                       # sets up nn.Module's bookkeeping; must come first
        self.d_emb = d_emb                       # embedding size, needed again in forward

        # Input = point (2) concatenated with its timestep embedding (d_emb)
        self.net = nn.Sequential(
            nn.Linear(2 + d_emb, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),    nn.SiLU(),
            nn.Linear(hidden, hidden),    nn.SiLU(),
            nn.Linear(hidden, 2),                # output: one noise value per coordinate
        )

        # Zero-init the last layer: eps_hat = 0 for every input at the start,
        # so the initial loss is E[eps^2] = Var(eps) = 1 (check 3.1)
        nn.init.zeros_(self.net[-1].weight)      # (2, hidden)
        nn.init.zeros_(self.net[-1].bias)        # (2,)

    def forward(self, x, t):
        e = timestep_embedding(t, self.d_emb)    # (B, d_emb): label for the noise level
        h = torch.cat((x, e), dim=-1)            # (B, 2 + d_emb): point + its label, side by side
        return self.net(h)                       # (B, 2): predicted noise eps_hat
