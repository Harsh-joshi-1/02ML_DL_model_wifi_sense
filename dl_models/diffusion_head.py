"""Lightweight Conditional DDIM Diffusion head for 3D pose refinement."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-4, 0.999).float()


class ConditionalDDIMHead(nn.Module):
    """Conditional DDIM denoiser over flattened 3D pose targets ``[B, target_dim]``."""

    def __init__(
        self,
        cond_dim: int = 128,
        target_dim: int = 17 * 3,
        hidden_dim: int = 256,
        timesteps: int = 100,
    ) -> None:
        super().__init__()
        self.target_dim = int(target_dim)
        self.timesteps = int(timesteps)

        betas = _cosine_beta_schedule(self.timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cond_proj = nn.Linear(cond_dim, hidden_dim * 2)  # FiLM scale + shift
        self.net = nn.Sequential(
            nn.Linear(target_dim + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, target_dim),
        )

    def predict_eps(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_norm = (t.float() / float(self.timesteps)).unsqueeze(-1)  # [B, 1]
        t_emb = self.time_mlp(t_norm)  # [B, H]
        scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
        t_emb = t_emb * (1.0 + scale) + shift
        return self.net(torch.cat([x_t, t_emb], dim=-1))

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        s1 = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        s2 = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return s1 * x_0 + s2 * noise

    def training_loss(self, x_0: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        bsz = x_0.shape[0]
        x_flat = x_0.reshape(bsz, self.target_dim)
        t = torch.randint(0, self.timesteps, (bsz,), device=x_0.device, dtype=torch.long)
        noise = torch.randn_like(x_flat)
        x_t = self.q_sample(x_flat, t, noise)
        eps_pred = self.predict_eps(x_t, t, cond)
        return F.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        num_inference_steps: int = 8,
        num_hypotheses: int = 1,
    ) -> torch.Tensor:
        """Deterministic DDIM sampling returning ``[B, target_dim]`` (mean over hypotheses)."""
        bsz = cond.shape[0]
        step_indices = torch.linspace(self.timesteps - 1, 0, num_inference_steps, device=cond.device).long()

        hyps = []
        for _ in range(num_hypotheses):
            x = torch.randn(bsz, self.target_dim, device=cond.device)
            for idx_pos, t_val in enumerate(step_indices):
                t = torch.full((bsz,), int(t_val.item()), device=cond.device, dtype=torch.long)
                eps = self.predict_eps(x, t, cond)
                alpha_bar = self.alphas_cumprod[t].unsqueeze(-1)
                x0_pred = (x - torch.sqrt(1.0 - alpha_bar) * eps) / torch.sqrt(alpha_bar).clamp(min=1e-6)
                if idx_pos == len(step_indices) - 1:
                    x = x0_pred
                else:
                    t_next = step_indices[idx_pos + 1]
                    alpha_next = self.alphas_cumprod[t_next]
                    x = torch.sqrt(alpha_next) * x0_pred + torch.sqrt(1.0 - alpha_next) * eps
            hyps.append(x)

        return torch.stack(hyps, dim=0).mean(dim=0)  # [B, target_dim]
