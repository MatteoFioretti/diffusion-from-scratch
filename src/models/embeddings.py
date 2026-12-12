import torch


def timestep_embedding(t, d):
    """Sinusoidal timestep embedding (Vaswani et al. 2017, section 3.5).

    t: (B,) integer timesteps, d: even embedding size
    returns: (B, d) = [sin(omega_i t) for i < d/2, cos(omega_i t) for i < d/2],
             omega_i = 10000^(-i/(d/2)), all values in [-1, 1]
    """
    h = d//2
    i = torch.arange(h, device=t.device)
    omega = 1/10000**(i/h)
    args = torch.outer(t.float(), omega)
    emb = torch.cat((torch.sin(args), torch.cos(args)), dim=-1)
    return emb
