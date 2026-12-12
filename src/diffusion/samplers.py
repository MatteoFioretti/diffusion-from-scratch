import torch

def sample(model, schedule, N, T, seed, snap_times=(1000, 750, 500, 250, 100, 0), y=None, w=0.0,
           shape=(2,), device="cpu", return_x0=False):
    """Ancestral sampling, Ho et al. 2020 Algorithm 2, with sigma_t^2 = beta_tilde_t.

    x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_hat) + sqrt(beta_tilde_t) * z
    (beta_tilde_1 = 0, so the last step adds no noise)

    y: int class 0..K-1 (or NULL) to sample from; None = unconditional (lab03)
    w: guidance weight, eps_tilde = (1 + w) eps(x, t, y) - w eps(x, t, NULL); w = 0 is plain conditional
    shape:  shape of ONE sample: (2,) for 2D points (default, Cards 2-3), (1, 32, 32) for MNIST
    device: where the model runs ("cpu" or "cuda"). All noise comes from one CPU generator and is
            moved to the device, so a seed gives the same starting noise and z sequence on any device
    return_x0: also return {t: x0_hat}, the model's estimate of the clean sample at each t in
            snap_times (t >= 1): x0_hat = (x_t - sqrt(1 - alpha_bar_t) eps_hat) / sqrt(alpha_bar_t)

    returns: x_0 (N, *shape) and {t: x_t} for every t in snap_times, all on the CPU;
             with return_x0=True, also {t: x0_hat} (CPU)
    """
    snap_times = set(snap_times)                 # set: fast "is t in it?" test
    snapshots = {}
    x0_snapshots = {}
    shape = tuple(shape)

    g = torch.Generator().manual_seed(seed)
    x = torch.randn((N,) + shape, generator=g).to(device)     # x_T: pure noise
    snapshots[T] = x.cpu().clone()                             # save the starting point (t = T)
    if y is not None:
        y_batch = torch.full((N,), y, device=device)
        null_batch = torch.full((N,), model.null_label, device=device)
    with torch.no_grad():
        for t in range(T, 0, -1):                     # T, T-1, ..., 1
            t_batch = torch.full((N,), t, dtype=torch.long, device=device)
            if y is None:
                eps_hat = model(x, t_batch)
            else:
                eps_c = model(x, t_batch, y_batch)
                eps_u = model(x, t_batch, null_batch)
                eps_hat = (1+w)*eps_c - w*eps_u
            alpha_t     = schedule["alpha"][t]                       # scalar tensors: all N samples share the same t
            beta_t      = schedule["beta"][t]
            alpha_bar_t = schedule["alpha_bar"][t]
            if return_x0 and t in snap_times:         # x still holds x_t here
                x0_hat = (x - torch.sqrt(1 - alpha_bar_t) * eps_hat) / torch.sqrt(alpha_bar_t)
                x0_snapshots[t] = x0_hat.cpu().clone()
            mean = (1 / torch.sqrt(alpha_t)) * (x - beta_t / torch.sqrt(1 - alpha_bar_t) * eps_hat)   # (N, *shape)
            beta_tilde = schedule["posterior_variance"]
            z = torch.randn((N,) + shape, generator=g).to(device)
            x = mean + torch.sqrt(beta_tilde[t]) * z

            if (t - 1) in snap_times:                 # x now holds x_{t-1}
                snapshots[t - 1] = x.cpu().clone()

    if return_x0:
        return x.cpu(), snapshots, x0_snapshots
    return x.cpu(), snapshots