import torch

def sample(model, schedule, N, T, seed, snap_times=(1000, 750, 500, 250, 100, 0), y=None, w=0.0):
    """Ancestral sampling, Ho et al. 2020 Algorithm 2, with sigma_t^2 = beta_tilde_t.

    x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_hat) + sqrt(beta_tilde_t) * z
    (beta_tilde_1 = 0, so the last step adds no noise)

    y: int class 0..K-1 (or NULL) to sample from; None = unconditional (lab03)
    w: guidance weight, eps_tilde = (1 + w) eps(x, t, y) - w eps(x, t, NULL); w = 0 is plain conditional
    
    returns: x_0 (N, 2) and {t: x_t} for every t in snap_times
    """
    snap_times = set(snap_times)                 # set: fast "is t in it?" test
    snapshots = {}

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, 2, generator=g)                # x_T: pure noise
    snapshots[T] = x.clone()                          # save the starting point (t = 1000)
    if y is not None:
        y_batch= torch.full((N,), y)
        null_batch = torch.full((N,), model.null_label)
    with torch.no_grad():
        for t in range(T, 0, -1):                     # T, T-1, ..., 1
            t_batch = torch.full((N,), t, dtype=torch.long)
            if y is None:
                eps_hat = model(x, t_batch)
            else:
                eps_c = model(x,t_batch, y_batch)
                eps_u = model(x, t_batch, null_batch)
                eps_hat = (1+w)*eps_c - w*eps_u
            alpha_t     = schedule["alpha"][t]                       # scalar tensors: all N points share the same t
            beta_t      = schedule["beta"][t]   
            alpha_bar_t = schedule["alpha_bar"][t]
            mean = (1 / torch.sqrt(alpha_t)) * (x - beta_t / torch.sqrt(1 - alpha_bar_t) * eps_hat)   # (N, 2)
            beta_tilde = schedule["posterior_variance"]
            z = torch.randn(N, 2, generator=g)
            x = mean + torch.sqrt(beta_tilde[t]) * z
            
            if (t - 1) in snap_times:                 # x now holds x_{t-1}
                snapshots[t - 1] = x.clone()

    return x, snapshots
