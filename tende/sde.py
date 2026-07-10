"""Variance-preserving SDE utilities (Song et al., 2020) used by TENDE.

The forward process is dX_t = f_t X_t dt + g_t dW_t on t in [0, 1] with
f_t = -beta(t)/2, g_t = sqrt(beta(t)) and a linear schedule
beta(t) = beta_min + (beta_max - beta_min) t.

Closed forms used throughout (k_t = exp(-1/2 int_0^t beta)):
  X_t | X_0 = x  ~  N(k_t x, (1 - k_t^2) I)
so ``var(t) = 1 - k_t^2`` is the transition variance appearing as
``k_t^2 int_0^t k_s^{-2} g_s^2 ds`` in the paper.

Importance sampling: the KL estimator e(p, q) integrates
g_t^2 / (2 var(t)) * E||eps_p - eps_q||^2 over t. We sample t from
q(t) ∝ g_t^2 / var(t) = beta(t) / var(t), whose CDF is available in closed
form: d/dt logit(var(t)) = beta(t) / var(t), hence the normalising constant
over [t_min, 1] is Z = logit(var(1)) - logit(var(t_min)) and sampling reduces
to a sigmoid of a uniform draw followed by inverting the quadratic
int_0^t beta.
"""

from __future__ import annotations

import math

import torch


class VPSDE:
    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0, t_min: float = 1e-5):
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.t_min = t_min

    def beta(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta_min + (self.beta_max - self.beta_min) * t

    def int_beta(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t**2

    def k(self, t: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * self.int_beta(t))

    def var(self, t: torch.Tensor) -> torch.Tensor:
        return 1.0 - torch.exp(-self.int_beta(t))

    def std(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(self.var(t))

    def g2(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta(t)

    def diffuse(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Sample X_t | X_0 = x0 exactly; t is broadcast over the batch."""
        t = t.view(-1, *([1] * (x0.dim() - 1)))
        return self.k(t) * x0 + self.std(t) * eps

    def _logit_var(self, t: float) -> float:
        v = 1.0 - math.exp(-(self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t**2))
        return math.log(v) - math.log1p(-v)

    @property
    def importance_normalizer(self) -> float:
        """Z = int_{t_min}^{1} beta(t)/var(t) dt."""
        return self._logit_var(1.0) - self._logit_var(self.t_min)

    def t_from_var(self, v: torch.Tensor) -> torch.Tensor:
        """Invert var(t) = v for t (quadratic in t)."""
        b = -torch.log1p(-v)  # int_beta(t)
        bmin, bdiff = self.beta_min, self.beta_max - self.beta_min
        return (-bmin + torch.sqrt(bmin**2 + 2.0 * bdiff * b)) / bdiff

    def sample_t_importance(self, n: int, device=None) -> torch.Tensor:
        """Draw t ~ q(t) ∝ beta(t)/var(t) on [t_min, 1]."""
        lo, hi = self._logit_var(self.t_min), self._logit_var(1.0)
        u = torch.rand(n, device=device) * (hi - lo) + lo
        v = torch.sigmoid(u)
        return self.t_from_var(v).clamp(self.t_min, 1.0)

    def chi(self, t: torch.Tensor, sigma: float) -> torch.Tensor:
        """Variance chi_t = k_t^2 sigma^2 + var(t) of the diffused Gaussian
        reference N(0, sigma^2 I); its score is -x / chi_t."""
        k2 = torch.exp(-self.int_beta(t))
        return k2 * sigma**2 + (1.0 - k2)
