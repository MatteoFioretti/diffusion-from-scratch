import torch
from src.models.mlp import MLPDenoiser
from src.diffusion.forward import q_sample


def train(data, schedule, hidden=128, lr=1e-3, T=1000, batch_size=1024, steps=5000,
          labels=None, num_classes=None, p_uncond=0.1):
    """Train a fresh MLPDenoiser with L_simple (Ho et al. 2020, Algorithm 1),
    optionally class-conditional with conditioning dropout (Ho & Salimans 2022).

    data:        (N, 2) training points
    schedule:    float32 dict from linear_schedule
    labels:      (N,) int64 class of each point in 0..K-1, or None (unconditional, the lab03 model)
    num_classes: K; the model gets a label table with K + 1 rows, row K = NULL
    p_uncond:    probability that a training label is replaced by NULL, independently per
                 example. Rows 0..K-1 learn p(x | y = k); the NULL row learns p(x).
    Adam + cosine LR decay to 0 (needed for check 3.6, see lab03 notes).

    returns: model, losses (average loss over each block of 500 steps)
    """
    N = len(data)
    model = MLPDenoiser(hidden=hidden, num_classes=num_classes)   # num_classes=None -> no label table
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    losses = []
    running = 0.0
    for step in range(1, steps + 1):
        # One training example per batch row: a data point, a timestep, a noise draw
        idx = torch.randint(0, N, (batch_size,))           # (B,) random rows of the dataset
        x0 = data[idx]                                     # (B, 2) clean points
        t = torch.randint(1, T + 1, (batch_size,))         # (B,)   uniform timesteps in 1..T
        eps = torch.randn_like(x0)                         # (B, 2) the noise to predict
        xt = q_sample(schedule, x0, t, eps)                # (B, 2) noisy points, Ho et al. eq. 4

        if labels is not None:
            y = labels[idx]                                # (B,) same idx: each point keeps its own label
            y_tilde = drop_labels(y=y, p_uncond=p_uncond, null_label=model.null_label)   # (B,) ~10% NULL
            eps_hat = model(xt, t, y_tilde)                # (B, 2) eps_theta(x_t, t, y_tilde)
        else:
            eps_hat = model(xt, t)                         # (B, 2) eps_theta(x_t, t), lab03 path

        loss = torch.mean(torch.square(eps_hat - eps))     # L_simple: MSE between predicted and true noise

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()                                   # cosine decay of the LR, once per step

        running += loss.item()
        if step % 500 == 0:
            avg = running / 500
            losses.append(avg)
            # print(f"step {step:5d}: loss = {avg:.4f}")
            running = 0.0
    return model, losses


def drop_labels(y, p_uncond, null_label):
    """Conditioning dropout: replace each label by NULL with probability p_uncond.

    One independent coin flip per example, which never looks at the data. That independence
    is what makes the NULL row learn the unconditional model p(x) (see lab04, step 1).

    y: (B,) int64 labels; null_label: int (= K)  ->  y_tilde: (B,) int64, a new tensor (y unchanged)
    """
    mask = torch.rand(len(y)) < p_uncond              # (B,) bool, True with probability p_uncond
    y_tilde = torch.where(mask, null_label, y)        # NULL where mask is True, the original label elsewhere
    return y_tilde