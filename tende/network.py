"""Amortized denoising score network (Appendix D of the paper).

A U-Net-style MLP with residual blocks, skip connections and GroupNorm.
The network takes the concatenation of the three variables [Y, X, Z] together
with an encoding vector [e1, e2, e3] in {-1, 0, 1}^3 specifying the role of
each input (1: variable whose score is learned, 0: conditioning signal,
-1: marginalized, i.e. the input is zeroed). Diffusion time is embedded with a
sinusoidal embedding followed by a two-layer GELU MLP and injected into every
residual block through a scale-shift mechanism. The output layer is
zero-initialized. The network predicts the noise added to Y; the score is
recovered as S = -eps_hat / std(t).

Variable-lag extension: the encoding generalizes from the 3-slot per-variable
vector to a (1 + K + L)-slot per-lag vector (``enc_dim``), one slot per source
lag and per target lag, with the same {-1, 0, 1} semantics per slot.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / (half - 1)
        )
        args = t[:, None] * freqs[None, :] * 1000.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResidualBlock(nn.Module):
    """GroupNorm -> scale-shift(time) -> GELU -> Linear, twice, with residual."""

    def __init__(self, dim: int, time_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, dim)
        self.lin1 = nn.Linear(dim, dim)
        self.norm2 = nn.GroupNorm(groups, dim)
        self.lin2 = nn.Linear(dim, dim)
        self.time_proj = nn.Linear(time_dim, 2 * dim)
        self.act = nn.GELU()

    def forward(self, h: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.time_proj(temb).chunk(2, dim=-1)
        out = self.norm1(h) * (1.0 + scale) + shift
        out = self.lin1(self.act(out))
        out = self.lin2(self.act(self.norm2(out)))
        return h + out


class ScoreNet(nn.Module):
    def __init__(
        self,
        dim_y: int,
        dim_x: int,
        dim_z: int,
        hidden: int = 128,
        n_blocks: int = 2,
        time_dim: int = 128,
        groups: int = 8,
        enc_dim: int = 3,  # Added to incorporate the per-lag role encoding (1 + K + L slots) to enable variable (k, l)
    ):
        super().__init__()
        self.dim_y, self.dim_x, self.dim_z = dim_y, dim_x, dim_z
        # Original Implementation - Now not needed
        # in_dim = dim_y + dim_x + dim_z + 3  # + encoding vector
        # Added to incorporate a configurable encoding width to enable variable (k, l)
        self.enc_dim = enc_dim
        in_dim = dim_y + dim_x + dim_z + enc_dim  # + encoding vector

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.in_proj = nn.Linear(in_dim, hidden)
        self.down = nn.ModuleList(
            [ResidualBlock(hidden, time_dim, groups) for _ in range(n_blocks)]
        )
        self.mid = ResidualBlock(hidden, time_dim, groups)
        self.up = nn.ModuleList(
            [ResidualBlock(hidden, time_dim, groups) for _ in range(n_blocks)]
        )
        self.fuse = nn.ModuleList(
            [nn.Linear(2 * hidden, hidden) for _ in range(n_blocks)]
        )
        self.out_norm = nn.GroupNorm(groups, hidden)
        self.out_proj = nn.Linear(hidden, dim_y)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.act = nn.GELU()

    def forward(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        z: torch.Tensor,
        t: torch.Tensor,
        enc: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the noise on Y.

        y: (B, dim_y) diffused target; x: (B, dim_x), z: (B, dim_z) clean
        conditioning inputs (already zeroed if marginalized); t: (B,);
        enc: (B, 3) role encoding.
        """
        temb = self.time_embed(t)
        h = self.in_proj(torch.cat([y, x, z, enc], dim=-1))
        skips = []
        for block in self.down:
            h = block(h, temb)
            skips.append(h)
        h = self.mid(h, temb)
        for block, fuse in zip(self.up, self.fuse):
            h = fuse(torch.cat([h, skips.pop()], dim=-1))
            h = block(h, temb)
        return self.out_proj(self.act(self.out_norm(h)))
