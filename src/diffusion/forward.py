def q_sample(schedule, x_0, t, noise):
    """Closed-form forward jump, Ho et al. 2020 eq. (4):
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

    schedule: dict from linear_schedule (tables of length T+1, option B indexing)
    x_0:      clean data, shape (B, ...), e.g. (B, 1, 28, 28) images or (B, 2) points
    t:        timesteps, shape (B,), integer dtype, values in 0..T
    noise:    standard Gaussian, same shape as x_0
    returns:  x_t, same shape as x_0
    """
    B = x_0.shape[0]
    shape = (B,) + (1,) * (x_0.ndim - 1)
    a = schedule["sqrt_alpha_bar"][t].reshape(shape)
    s = schedule["sqrt_one_minus_alpha_bar"][t].reshape(shape)
    return a * x_0 + s * noise