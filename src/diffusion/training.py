import torch
from src.models.mlp import MLPDenoiser
from src.diffusion.forward import q_sample

def train(data, schedule, hidden=128, lr=1e-3, T=1000, batch_size=1024, steps=5000):
    """Train a fresh MLPDenoiser with L_simple (Ho et al. 2020, Algorithm 1).

    data: (N, 2) training points; schedule: float32 dict from linear_schedule.
    Adam + cosine LR decay to 0 (needed for check 3.6, see lab03 notes).
    returns: model, losses (average loss over each block of 500 steps)
    """
    N = len(data)
    model=MLPDenoiser(hidden=hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    losses = []
    running = 0.0
    for step in range(1, steps+1):
        idx = torch.randint(0, N, (batch_size,))
        x0 = data[idx]
        t = torch.randint(1, T+1, (batch_size,) )
        eps = torch.randn_like(x0)
        xt = q_sample(schedule, x0, t, eps)
        eps_hat = model(xt, t)
        loss = torch.mean(torch.square(eps_hat - eps))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        running += loss.item()
        if step%500 == 0:
            avg = running/500
            losses.append(avg)
            #print(f"step {step:5d}: loss = {avg:.4f}")
            running = 0.0
    return model, losses
