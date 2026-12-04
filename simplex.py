"""Simplex Diffusion Models (SDMs).

Deschenaux, Galashov, Campbell, Wenliang, Thornton, Doucet,
De Bortoli. "Simplex Diffusion Models", arXiv:2609.35553.

Equation / section numbers below refer to that paper.

All simplex states P_t are stored in log-space (log P_t). With a
uniform prior over N ~ 50k tokens, the Dirichlet parameters of the
non-data coordinates are ~ c_t / N, and Gamma variates with such
small shapes underflow to 0 in float32. Working with log-Gamma
variates and normalizing with a logsumexp keeps every row valid.
Note that `softmax(log P_t) = P_t`, so a log-state can be fed to the
expected-embedding path of `models.dit.EmbeddingLayer` directly.
"""

import torch


def sample_log_gamma(shape_param):
  """Elementwise log X with X ~ Gamma(shape_param, 1).

  For a < 1 we use the boosting identity of Alg. 3:
  X = Y * U^(1/a) with Y ~ Gamma(a + 1), U ~ U(0, 1), evaluated
  in log-space. Entries with a == 0 are degenerate at X = 0
  (log X = -inf), following the boundary convention of Sec. A.1.
  """
  a = shape_param
  is_small = a < 1
  log_y = torch._standard_gamma(
    torch.where(is_small, a + 1, a)).log()
  # 1 - U lies in (0, 1], so its log is finite.
  log_u = torch.log1p(- torch.rand_like(a))
  boost = torch.where(
    is_small, log_u / a.clamp_min(torch.finfo(a.dtype).tiny), 0.)
  return torch.where(a > 0, log_y + boost, - float('inf'))


def sample_log_dirichlet(concentration):
  """log P with P ~ Dir(concentration) along the last axis."""
  log_g = sample_log_gamma(concentration)
  return log_g - torch.logsumexp(log_g, dim=-1, keepdim=True)


def sample_log_beta(a, b):
  """(log W, log(1 - W)) with W ~ Beta(a, b)."""
  log_ga = sample_log_gamma(a)
  log_gb = sample_log_gamma(b)
  log_norm = torch.logaddexp(log_ga, log_gb)
  return log_ga - log_norm, log_gb - log_norm


def dirichlet_params(x0, alpha, conc, vocab_size):
  """beta_t(e_x0, pi) = c_t (alpha_t e_x0 + (1 - alpha_t) pi), eq. (3).

  Args:
    x0: int tensor (B, L), clean (or predicted) tokens.
    alpha: float tensor broadcastable to (B, L).
    conc: float tensor broadcastable to (B, L), c_t.
    vocab_size: N, with the uniform prior pi = 1 / N.

  Returns:
    float32 tensor (B, L, N).
  """
  alpha = torch.as_tensor(alpha, dtype=torch.float32,
                          device=x0.device).expand(x0.shape)
  conc = torch.as_tensor(conc, dtype=torch.float32,
                         device=x0.device).expand(x0.shape)
  beta = (conc * (1 - alpha) / vocab_size)[..., None].repeat(
    1, 1, vocab_size)
  beta.scatter_add_(-1, x0[..., None], (conc * alpha)[..., None])
  return beta


class ConcentrationSchedule:
  """Concentration c_t, parameterized via the normalized variance
  nu_t = 1 / (c_t + 1) of Sec. 4.2, i.e. c_t = 1 / nu_t - 1.

  Types:
    constant:            nu_t = nu_0.
    constant-linear:     nu_t = nu_0 for t < ell, then linear from
                         nu_0 (at t = ell) to nu_1 (at t = 1).
    inverse-temperature: c_t = eps / (1 - alpha_t) (Sec. 3.1).
  """
  def __init__(self, type, nu_0=0.2, nu_1=0.5, ell=0.2, eps=4.0):
    assert type in {'constant', 'constant-linear',
                    'inverse-temperature'}, type
    self.type = type
    self.nu_0 = nu_0
    self.nu_1 = nu_1
    self.ell = ell
    self.eps = eps
    if type != 'inverse-temperature':
      assert 0 < nu_0 < 1 and 0 < nu_1 < 1
      assert 0 <= ell < 1

  def __call__(self, t, alpha_t):
    if self.type == 'inverse-temperature':
      return self.eps / (1 - alpha_t).clamp_min(1e-6)
    if self.type == 'constant':
      nu = torch.full_like(t, self.nu_0)
    else:
      frac = ((t - self.ell) / (1 - self.ell)).clamp_min(0)
      nu = self.nu_0 + frac * (self.nu_1 - self.nu_0)
    return 1 / nu - 1


def simplex_transition(log_p_t, x0, alpha_s, alpha_t, conc_s,
                       conc_t, kappa, vocab_size):
  """One reverse step P_t -> P_s ~ p_{s|0,t}(. | e_x0, P_t),
  Prop. 3.3 / Alg. 2, applied independently per position (Sec. C.1).

  Args:
    log_p_t: (B, L, N) log of the current simplex state.
    x0: (B, L) clean tokens sampled from the denoiser.
    alpha_s, alpha_t, conc_s, conc_t: python floats; s < t.
    kappa: churn in [0, 1]. kappa = 1 resamples P_s ~ p_{s|0}.

  Returns:
    (B, L, N) log P_s.
  """
  b_s = conc_s * (1 - alpha_s)
  b_t = conc_t * (1 - alpha_t)
  r = min(1., b_s / b_t)
  rho = (1 - kappa) * r

  beta_t = dirichlet_params(x0, alpha_t, conc_t, vocab_size)
  beta_s = dirichlet_params(x0, alpha_s, conc_s, vocab_size)
  log_v = sample_log_dirichlet((beta_s - rho * beta_t).clamp_min(0))
  if rho == 0:
    # W ~ Beta(0, c_s) is degenerate at 0, so P_s = V.
    return log_v

  shape = log_p_t.shape[:-1]
  log_w, log_1m_w = sample_log_beta(
    torch.full(shape, rho * conc_t, device=log_p_t.device),
    torch.full(shape, conc_s - rho * conc_t,
               device=log_p_t.device))
  if rho == 1:
    log_p_thin = log_p_t
  else:
    # Multiplicative thinning (Prop. A.2).
    log_b, _ = sample_log_beta(rho * beta_t, (1 - rho) * beta_t)
    log_p_thin = (log_b + log_p_t).log_softmax(-1)
  return torch.logaddexp(log_w[..., None] + log_p_thin,
                         log_1m_w[..., None] + log_v)


def _interp(x, xp, fp):
  """np.interp for increasing 1D xp, clamped at the endpoints."""
  idx = torch.searchsorted(xp, x.contiguous()).clamp(1, len(xp) - 1)
  x_lo, x_hi = xp[idx - 1], xp[idx]
  f_lo, f_hi = fp[idx - 1], fp[idx]
  w = ((x - x_lo) / (x_hi - x_lo).clamp_min(1e-12)).clamp(0, 1)
  return f_lo + w * (f_hi - f_lo)


class AdaptiveTimeSampler(torch.nn.Module):
  """Adaptive time sampler of Sec. J.1.

  Keeps a ring buffer of (t, L_t) pairs. Every `update_every` steps
  after `warmup_steps`, it estimates the loss profile with the mean
  loss in `num_bins` uniform bins (linearly interpolated between bin
  centers), sets q(t) ∝ max(0, dL/dt), tracks an EMA of q, and
  stores the CDF on a grid of `grid_size` points for inverse
  transform sampling. The same CDF yields the adaptive sampling grid.

  Deviation from the paper: the CDF is built from
  (1 - uniform_mix) * q_EMA + uniform_mix * U(0, 1). Without this
  floor the sampler can lock itself out of low noise levels: the loss
  profile is estimated only from times it sampled, a region it stops
  sampling gets a flat (clamped) estimate, hence dL/dt = 0 and zero
  density, and is never sampled again. On OWT this left t < 0.6
  untrained after 100k steps. uniform_mix = 0 recovers the paper.
  """
  def __init__(self, buffer_size=524_288, warmup_steps=1000,
               update_every=50, num_bins=50, ema=0.9,
               grid_size=1000, uniform_mix=0.):
    super().__init__()
    assert 0 <= uniform_mix <= 1
    self.uniform_mix = uniform_mix
    self.warmup_steps = warmup_steps
    self.update_every = update_every
    self.num_bins = num_bins
    self.ema = ema
    self.register_buffer('buf_t', torch.zeros(buffer_size))
    self.register_buffer('buf_loss', torch.zeros(buffer_size))
    self.register_buffer('buf_ptr', torch.zeros((), dtype=torch.long))
    self.register_buffer('buf_count',
                         torch.zeros((), dtype=torch.long))
    self.register_buffer('t_grid', torch.linspace(0, 1, grid_size))
    self.register_buffer('density', torch.ones(grid_size))
    self.register_buffer('cdf', torch.linspace(0, 1, grid_size))
    self.register_buffer('is_fitted',
                         torch.zeros((), dtype=torch.bool))
    self.register_buffer('last_fit_step',
                         torch.full((), -1, dtype=torch.long))

  @torch.no_grad()
  def push(self, t, loss):
    t, loss = t.flatten().float(), loss.flatten().float()
    size = self.buf_t.numel()
    idx = (self.buf_ptr + torch.arange(len(t), device=t.device)) % size
    self.buf_t[idx] = t
    self.buf_loss[idx] = loss
    self.buf_ptr.copy_((self.buf_ptr + len(t)) % size)
    self.buf_count.copy_(
      torch.clamp(self.buf_count + len(t), max=size))

  @torch.no_grad()
  def maybe_update(self, step):
    if (step < self.warmup_steps
        or step % self.update_every != 0
        or step == self.last_fit_step):
      return
    self.last_fit_step.fill_(step)
    n = int(self.buf_count)
    t, loss = self.buf_t[:n], self.buf_loss[:n]
    bins = (t * self.num_bins).long().clamp(0, self.num_bins - 1)
    sums = torch.zeros(self.num_bins, device=t.device).scatter_add_(
      0, bins, loss)
    counts = torch.zeros(self.num_bins, device=t.device).scatter_add_(
      0, bins, torch.ones_like(loss))
    nonempty = counts > 0
    if nonempty.sum() < 2:
      return
    centers = (torch.arange(self.num_bins, device=t.device) + 0.5
               ) / self.num_bins
    loss_profile = _interp(self.t_grid, centers[nonempty],
                           (sums / counts.clamp_min(1))[nonempty])
    q = torch.diff(loss_profile).clamp_min(0)
    # Finite differences live between grid points; average them back.
    q = torch.cat([q[:1], (q[1:] + q[:-1]) / 2, q[-1:]])
    if q.sum() <= 0:
      return
    q = q / torch.trapezoid(q, self.t_grid)
    if self.is_fitted:
      q = self.ema * self.density + (1 - self.ema) * q
    self.density.copy_(q)
    # The floor is applied after the EMA so that it does not compound.
    q = (1 - self.uniform_mix) * q + self.uniform_mix
    cdf = torch.cat([
      torch.zeros(1, device=q.device),
      torch.cumulative_trapezoid(q, self.t_grid)])
    self.cdf.copy_(cdf / cdf[-1])
    self.is_fitted.fill_(True)

  def inverse_cdf(self, u):
    if not self.is_fitted:
      return u
    return _interp(u, self.cdf, self.t_grid)
