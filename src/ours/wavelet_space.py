"""Scheme B: affine the noisy wavelet, self-attend on that grid, invert to time-domain noise.

There is no cross-attention between the series and the wavelet. Text still
builds one multiply and one shift per scale. Attention runs along time inside
each scale, then along scale at each time.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ours.sparse_map import QwenTokenEncoder, TextAffine, apply_affine
from ours.text import sinusoidal_time
from step1.cwt import cwt_coeff, icwt_coeff


class WaveletBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm_time = nn.LayerNorm(d_model)
        self.time_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_scale = nn.LayerNorm(d_model)
        self.scale_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, n_scale, length, width = hidden.shape
        time = hidden.reshape(batch * n_scale, length, width)
        mixed, _ = self.time_attn(self.norm_time(time), self.norm_time(time), self.norm_time(time), need_weights=False)
        time = time + mixed
        scale = time.reshape(batch, n_scale, length, width).permute(0, 2, 1, 3).reshape(batch * length, n_scale, width)
        mixed, _ = self.scale_attn(self.norm_scale(scale), self.norm_scale(scale), self.norm_scale(scale), need_weights=False)
        scale = scale + mixed
        hidden = scale.reshape(batch, length, n_scale, width).permute(0, 2, 1, 3)
        return hidden + self.ff(self.norm_ff(hidden))


class WaveletSpaceDenoiser(nn.Module):
    def __init__(
        self,
        qwen_path: str,
        kernels: torch.Tensor,
        n_scale: int,
        length: int,
        d_model: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        n_steps: int = 50,
    ):
        super().__init__()
        self.n_scale = n_scale
        self.length = length
        self.caption = QwenTokenEncoder(qwen_path, d_model)
        self.affine = TextAffine(d_model, n_scale, n_branch=1, n_layers=1, n_steps=n_steps, n_heads=n_heads, length=length)
        self.register_buffer("kernels", kernels)
        self.scale_emb = nn.Parameter(torch.randn(n_scale, d_model) * 0.02)
        self.diff = nn.Embedding(n_steps, d_model)
        self.in_proj = nn.Linear(1, d_model)
        self.blocks = nn.ModuleList(WaveletBlock(d_model, n_heads) for _ in range(n_layers))
        self.out = nn.Linear(d_model, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.caption.model.eval()
        return self

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, captions: list[str], filters: torch.Tensor) -> torch.Tensor:
        tokens, pad = self.caption(captions)
        scale, shift, _gates = self.affine(tokens, pad, t)
        canvas = apply_affine(cwt_coeff(x_t, filters), scale, shift)
        positions = torch.arange(self.length, device=x_t.device)
        hidden = self.in_proj(canvas.unsqueeze(-1))
        hidden = hidden + self.scale_emb[None, :, None, :]
        hidden = hidden + sinusoidal_time(positions, hidden.shape[-1])[None, None, :, :]
        hidden = hidden + self.diff(t)[:, None, None, :]
        for block in self.blocks:
            hidden = block(hidden)
        coeff = self.out(hidden).squeeze(-1)
        return icwt_coeff(coeff, self.kernels)

    def losses(self, x_t: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, captions: list[str], filters: torch.Tensor):
        pred = self.forward(x_t, t, captions, filters)
        loss = F.mse_loss(pred, eps)
        return loss, {"noise": float(loss.detach())}
