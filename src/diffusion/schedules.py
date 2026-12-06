import torch


def linear_schedule(T=1000, beta_1=1e-4, beta_T=0.02, dtype=torch.float64):
    """Linear noise schedule of Ho et al. 2020 (section 4).

    Index convention (option B): every table has length T+1.
    Position t holds the paper's quantity at step t, for t = 1..T.
    Position 0 is padding meaning "no noise yet": beta_0 = 0, alpha_0 = 1, alpha_bar_0 = 1.
    """
    beta = torch.linspace(beta_1, beta_T, T, dtype=dtype)
    beta = torch.cat([torch.zeros(1, dtype=dtype), beta])
    alpha = 1 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    sqrt_alpha_bar = torch.sqrt(alpha_bar)
    sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar)
    alpha_bar_prev = torch.cat([torch.ones(1, dtype=dtype), alpha_bar[:-1]])
    sqrt_alpha_bar_prev = torch.sqrt(alpha_bar_prev)
    c0 = (sqrt_alpha_bar_prev * beta)/(1-alpha_bar)
    ct = (torch.sqrt(alpha) * (1-alpha_bar_prev))/(1-alpha_bar)
    beta_tilde = ((1-alpha_bar_prev)/(1-alpha_bar)) * beta
    return {
        "beta": beta,
        "alpha": alpha,
        "alpha_bar": alpha_bar,
        "sqrt_alpha_bar": sqrt_alpha_bar,
        "sqrt_one_minus_alpha_bar": sqrt_one_minus_alpha_bar,
        "alpha_bar_prev": alpha_bar_prev,
        "sqrt_alpha_bar_prev" : sqrt_alpha_bar_prev, 
        "posterior_mean_coef_x0" : c0, 
        "posterior_mean_coef_xt": ct,
        "posterior_variance": beta_tilde
    }