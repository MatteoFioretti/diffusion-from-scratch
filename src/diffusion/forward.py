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

def q_posterior(schedule, x_0, x_t, t):
    """
        Posterior of the forward process, Ho et al. 2020 eqs. (6)-(7):

        q(x_{t-1} | x_t, x_0) = N(mean, var), with
        mean = posterior_mean_coef_x0[t] * x_0 + posterior_mean_coef_xt[t] * x_t
        var  = posterior_variance[t]   (beta_tilde_t)

    schedule: dict from linear_schedule (tables of length T+1, option B indexing)
    x_0:      clean data, shape (B, ...), e.g. (B, 1, 28, 28) images or (B, 2) points
    x_t:      noised data at step t, same shape as x_0
    t:        timesteps, shape (B,), integer dtype, values in 1..T
              (t = 0 is undefined: the posterior tables hold nan there)
    returns:  (mean, var); mean has the shape of x_0,
              var has shape (B, 1, ..., 1) so that it broadcasts against x_0
    """
    B = x_0.shape[0]
    shape = (B,) + (1,) * (x_0.ndim - 1)
    c0 = schedule["posterior_mean_coef_x0"][t].reshape(shape)
    ct = schedule["posterior_mean_coef_xt"][t].reshape(shape)
    mean = c0*x_0 + ct*x_t
    var = schedule["posterior_variance"][t].reshape(shape)
    return mean, var