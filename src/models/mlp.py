import torch
from torch import nn

from src.models.embeddings import timestep_embedding


class MLPDenoiser(nn.Module):
    """Noise predictor eps_theta(x_t, t, y) for 2D points, optionally class-conditional.

    Unconditional (num_classes=None): eps_theta(x_t, t), exactly the lab03 model.
    Conditional (num_classes=K): a learned table of K + 1 label vectors, rows 0..K-1 for
    the real classes and row K for NULL ("no label"). The label vector is added to the
    timestep embedding, so the network body is the same in both cases.

    x: (B, 2) noisy points
    t: (B,) integer timesteps in 1..T
    y: (B,) int64 labels in 0..K (K = NULL), or None for the unconditional model
    returns eps_hat: (B, 2)
    """
    def __init__(self, d_emb=32, hidden=128, num_classes=None):
        super().__init__()                       # sets up nn.Module's bookkeeping; must come first
        self.d_emb = d_emb                       # embedding size, needed again in forward
        self.num_classes = num_classes           # K real classes, or None (unconditional)
        self.null_label = num_classes            # NULL index = K: one past the real classes

        # Learned label table, (K + 1, d_emb): one trainable vector per class, plus NULL.
        # nn.Embedding registers its weight as a parameter, so Adam updates it,
        # state_dict saves it and .to(device) moves it. The NULL row gets gradient only
        # from batch items whose label was dropped (step 3); that is how it learns p(x).
        if num_classes is not None:
            self.label_emb = nn.Embedding(self.num_classes + 1, self.d_emb)

        # Input = point (2) concatenated with the conditioning vector (d_emb):
        # emb(t), or emb(t) + emb(y) when a label is given
        self.net = nn.Sequential(
            nn.Linear(2 + d_emb, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),    nn.SiLU(),
            nn.Linear(hidden, hidden),    nn.SiLU(),
            nn.Linear(hidden, 2),                # output: one noise value per coordinate
        )

        # Zero-init the last layer: eps_hat = 0 for every input at the start,
        # so the initial loss is E[eps^2] = Var(eps) = 1 (check 3.1).
        # Side effect: at init the output ignores the label, and no gradient reaches
        # earlier layers or the label table until this layer moves (Step 2, checks 4-5).
        nn.init.zeros_(self.net[-1].weight)      # (2, hidden)
        nn.init.zeros_(self.net[-1].bias)        # (2,)

    def forward(self, x, t, y=None):
        e = timestep_embedding(t, self.d_emb)    # (B, d_emb): fixed sinusoidal code for the noise level
        if y is not None:
            if self.num_classes is None:
                raise ValueError("model has no label embedding: create it with num_classes=K")
            e = e + self.label_emb(y)            # (B, d_emb): add the learned label vector, component by component
        h = torch.cat((x, e), dim=-1)            # (B, 2 + d_emb): point + conditioning vector, side by side
        return self.net(h)                       # (B, 2): predicted noise eps_hat