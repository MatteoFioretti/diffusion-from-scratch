import torch
import math

"""
Dataset 1: K Gaussians evenly spaced on a circle of radius R.

    p(x) = (1/K) * sum_k N(x | mu_k, sigma^2 I),
    mu_k = R (cos theta_k, sin theta_k),   theta_k = 2*pi*k / K

Defaults: R = 2, sigma = 0.15. Neighbouring centres are 2R sin(pi/K) ≈ 1.53 apart,
about 10 sigma, so the K blobs are clearly separate.

Normalization: by the law of total variance, each coordinate has
    Var = sigma^2 (inside a blob) + R^2 / 2 (between blob centres),
so dividing by sqrt(sigma^2 + R^2/2) gives unit variance. Valid for K >= 3.
"""

def sample_gaussians_on_circle(N, K=8, R=2.0, sigma=0.15, seed=0, normalize=True,  return_labels=False):
    """Sample N points from the mixture above.

    return_labels: if True, also return the blob index of each point

    returns: points  (N, 2)  the samples
             centres (N, 2)  the centre mu_k each point was drawn around
             labels  (N,)    int64 in 0..K-1, only when return_labels=True
             Both points and centres are divided by the same std when normalize=True.
    """
    g = torch.Generator().manual_seed(seed)                 # local RNG: same seed -> same dataset

    # 1. Roll a fair K-sided die N times: which blob each point comes from
    k = torch.randint(0, K, size=(N,), generator=g)         # (N,)

    # 2. Turn each k into an angle, then into a centre on the circle
    theta = (2 * torch.pi / K) * k                          # (N,)
    centres = R * torch.stack((torch.cos(theta), torch.sin(theta)), dim=1)   # (N, 2)

    # 3. Add isotropic Gaussian noise around each centre
    z = torch.randn(N, 2, generator=g)                      # (N, 2), standard normal
    points = centres + sigma * z                            # (N, 2)

    # 4. Scale to unit variance with the theoretical std (one global number)
    if normalize:
        std = math.sqrt(sigma**2 + R**2 / 2)                # ≈ 1.422 for the defaults
        points = points / std
        centres = centres / std

    if return_labels:
        return points, centres, k
    
    return points, centres


"""
Dataset 2: a 2D swiss roll (spiral). The radius grows with the angle.

    s ~ Uniform[1.5*pi, 4.5*pi)          (1.5 turns, starting away from the origin)
    x = (s cos s, s sin s) + sigma * z,  z ~ N(0, I)

Normalization uses the empirical std (there is no simple closed form here),
with ONE global number so both axes shrink equally and the spiral keeps its shape.
Note: s is uniform in angle, not in arc length, so the inner arms are slightly denser.
"""
def swiss_roll(N, sigma=0.3, seed=0, normalize=True):
    """Sample N points on a noisy spiral.

    returns: points (N, 2)
    """
    g = torch.Generator().manual_seed(seed)                 # local RNG: same seed -> same dataset

    # 1. Curve parameter: affine map of U[0,1) to U[a, b)
    a, b = 1.5 * math.pi, 4.5 * math.pi
    u = torch.rand(N, generator=g)                          # (N,), uniform in [0, 1)
    s = a + (b - a) * u                                     # (N,), uniform in [a, b)

    # 2. Point on the spiral: radius s at angle s
    points = torch.stack((s * torch.cos(s), s * torch.sin(s)), dim=1)   # (N, 2)

    # 3. Gaussian noise so the curve becomes a band
    points = points + sigma * torch.randn(N, 2, generator=g)            # (N, 2)

    # 4. Centre each coordinate, then divide by one global std
    if normalize:
        points = points - points.mean(dim=0)                # mean ≈ (0, 0)
        points = points / points.std()                      # overall std = 1

    return points


