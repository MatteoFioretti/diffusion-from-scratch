import os

import torch
from src.models.mlp import MLPDenoiser
from src.diffusion.forward import q_sample


def train(data, schedule, hidden=128, lr=1e-3, T=1000, batch_size=1024, steps=5000,
          labels=None, num_classes=None, p_uncond=0.1,
          model=None, device="cpu", grad_clip=None, log_every=500, verbose=False,
          ckpt_path=None, ckpt_every=None):
    """Train a noise predictor with L_simple (Ho et al. 2020, Algorithm 1),
    optionally class-conditional with conditioning dropout (Ho & Salimans 2022).

    data:        (N, ...) training data: (N, 2) points (Cards 2-3) or (N, 1, 32, 32) images (Card 4)
    schedule:    float32 dict from linear_schedule
    labels:      (N,) int64 class of each example in 0..K-1, or None (unconditional)
    num_classes: K; with the default MLP, the label table gets K + 1 rows, row K = NULL
    p_uncond:    probability that a training label is replaced by NULL, independently per example
    model:       the network eps_theta(x_t, t[, y]) to train, e.g. a UNet. None builds a fresh
                 MLPDenoiser(hidden, num_classes), exactly as in Cards 2-3
    device:      "cpu" or "cuda". Model, data, labels and schedule are moved there once, so every
                 batch is drawn on the device (no per-step copies from the CPU)
    grad_clip:   max gradient norm (Ho et al. use 1.0), or None for no clipping (Cards 2-3)
    log_every:   steps per entry of `losses` (and per printed line when verbose=True)
    ckpt_path:   file for {model, optimizer, scheduler, step, losses}, written every ckpt_every steps
                 and at the end. If the file already exists, training RESUMES from it: this is what
                 survives a Colab/Kaggle disconnection (the full version with RNG states is Card 7)
    Adam + cosine LR decay to 0 over `steps` (needed for check 3.6, see lab03 notes).

    returns: model, losses (average loss over each block of log_every steps)
    """
    if model is None:
        model = MLPDenoiser(hidden=hidden, num_classes=num_classes)   # num_classes=None -> no label table
    model = model.to(device)
    data = data.to(device)
    if labels is not None:
        labels = labels.to(device)
    schedule = {k: v.to(device) for k, v in schedule.items()}   # q_sample indexes it with t on the device

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    losses = []
    start = 1

    if ckpt_path is not None and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        if ckpt["total_steps"] != steps:                  # the cosine schedule was built for the old length
            raise ValueError(f"{ckpt_path} belongs to a run of {ckpt['total_steps']} steps, not {steps}: "
                             f"use the same steps to resume, or a new ckpt_path to start over")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        losses = ckpt["losses"]
        start = ckpt["step"] + 1
        print(f"resumed from {ckpt_path} at step {ckpt['step']}")

    def save_checkpoint(step):
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "step": step, "total_steps": steps, "losses": losses}
        tmp = ckpt_path + ".tmp"
        torch.save(state, tmp)                             # write a temporary file first, then rename:
        os.replace(tmp, ckpt_path)                         # a disconnection mid-save never corrupts the last good file

    N = len(data)
    running = torch.zeros((), device=device)               # summed on the device: no GPU->CPU sync every step
    for step in range(start, steps + 1):
        # One training example per batch row: a data point, a timestep, a noise draw
        idx = torch.randint(0, N, (batch_size,), device=device)         # (B,) random rows of the dataset
        x0 = data[idx]                                                   # (B, ...) clean data
        t = torch.randint(1, T + 1, (batch_size,), device=device)       # (B,) uniform timesteps in 1..T
        eps = torch.randn_like(x0)                                       # (B, ...) the noise to predict
        xt = q_sample(schedule, x0, t, eps)                              # (B, ...) noisy data, Ho et al. eq. 4

        if labels is not None:
            y = labels[idx]                                # (B,) same idx: each example keeps its own label
            y_tilde = drop_labels(y=y, p_uncond=p_uncond, null_label=model.null_label)   # (B,) ~10% NULL
            eps_hat = model(xt, t, y_tilde)                # (B, ...) eps_theta(x_t, t, y_tilde)
        else:
            eps_hat = model(xt, t)                         # (B, ...) eps_theta(x_t, t)

        loss = torch.mean(torch.square(eps_hat - eps))     # L_simple: MSE between predicted and true noise

        optimizer.zero_grad()
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()                                   # cosine decay of the LR, once per step

        running += loss.detach()
        if step % log_every == 0:
            avg = running.item() / log_every
            losses.append(avg)
            if verbose:
                print(f"step {step:6d}: loss = {avg:.4f}   lr = {scheduler.get_last_lr()[0]:.2e}")
            running.zero_()
        if ckpt_path is not None and ckpt_every is not None and step % ckpt_every == 0:
            save_checkpoint(step)

    if ckpt_path is not None:
        save_checkpoint(steps)
    return model, losses


def drop_labels(y, p_uncond, null_label):
    """Conditioning dropout: replace each label by NULL with probability p_uncond.

    One independent coin flip per example, which never looks at the data. That independence
    is what makes the NULL row learn the unconditional model p(x) (see lab04, step 1).

    y: (B,) int64 labels; null_label: int (= K)  ->  y_tilde: (B,) int64, a new tensor (y unchanged)
    """
    mask = torch.rand(len(y), device=y.device) < p_uncond   # (B,) bool, True with probability p_uncond
    y_tilde = torch.where(mask, null_label, y)        # NULL where mask is True, the original label elsewhere
    return y_tilde