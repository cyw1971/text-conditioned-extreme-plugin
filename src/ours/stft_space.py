"""Scheme C1 / C2: STFT cell affine + dual-branch (PaCoDi-style) denoisers.

C1: time-domain diffusion; STFT only for affine + dual-branch estimate of time noise.
C2: STFT-native diffusion; noise, affine, and denoising all on complex cells;
    ISTFT is only used to read out a length-L series for metrics / visualization.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ours.sparse_map import QwenTokenEncoder


class STFTConfig:
    def __init__(self, length: int = 128, n_fft: int = 32, hop: int = 4):
        self.length = length
        self.n_fft = n_fft
        self.hop = hop
        self.win_length = n_fft
        self.n_freq = n_fft // 2 + 1
        self.n_frame = 1 + length // hop


def make_window(n_fft: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.hann_window(n_fft, periodic=True, device=device, dtype=dtype)


def stft_coeff(x: torch.Tensor, window: torch.Tensor, cfg: STFTConfig) -> torch.Tensor:
    """Normalized STFT. x (B, L) -> complex (B, F, T)."""
    return torch.stft(
        x,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop,
        win_length=cfg.win_length,
        window=window,
        center=True,
        normalized=True,
        onesided=True,
        return_complex=True,
    )


def istft_coeff(spec: torch.Tensor, window: torch.Tensor, cfg: STFTConfig) -> torch.Tensor:
    """Inverse STFT back to (B, L)."""
    return torch.istft(
        spec,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop,
        win_length=cfg.win_length,
        window=window,
        center=True,
        normalized=True,
        onesided=True,
        length=cfg.length,
    )


def zero_edge_imag(imag: torch.Tensor) -> torch.Tensor:
    imag = imag.clone()
    imag[:, 0, :] = 0.0
    imag[:, -1, :] = 0.0
    return imag


def sinusoidal_time(positions: torch.Tensor, d_model: int) -> torch.Tensor:
    """positions (T,) -> (T, d_model)."""
    half = d_model // 2
    device = positions.device
    dtype = positions.dtype if positions.is_floating_point() else torch.float32
    pos = positions.to(dtype=dtype)
    freq = torch.exp(torch.arange(half, device=device, dtype=dtype) * (-math.log(10000.0) / max(half, 1)))
    angles = pos[:, None] * freq[None, :]
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if d_model % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class CellAffine(nn.Module):
    """Per-cell real scale and complex shift from free text (no beg/mid/end schema).

    Each (f, τ) query carries frequency, frame index, continuous window time
    t_τ ≈ τ·hop, and diffusion step, then cross-attends caption tokens.
    """

    def __init__(
        self,
        d_model: int,
        n_freq: int,
        n_frame: int,
        n_steps: int,
        n_heads: int,
        hop: int = 4,
        scale_gain: float = 0.25,
        shift_gain: float = 0.25,
    ):
        super().__init__()
        self.n_freq = n_freq
        self.n_frame = n_frame
        self.n_steps = n_steps
        self.hop = hop
        self.scale_gain = scale_gain
        self.shift_gain = shift_gain
        self.freq_emb = nn.Parameter(torch.randn(n_freq, d_model) * 0.02)
        self.frame_emb = nn.Parameter(torch.randn(n_frame, d_model) * 0.02)
        self.time_proj = nn.Linear(d_model, d_model)
        self.diff_emb = nn.Embedding(n_steps, d_model)
        nn.init.zeros_(self.diff_emb.weight)
        self.cell_attn = nn.TransformerDecoder(self._layer(d_model, n_heads), num_layers=2)
        self.cell_head = nn.Linear(d_model, 3)
        self.gate_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.cell_head.weight)
        nn.init.zeros_(self.cell_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -2.0)

    @staticmethod
    def _layer(d_model: int, n_heads: int) -> nn.TransformerDecoderLayer:
        return nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )

    def forward(self, tokens: torch.Tensor, pad: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = tokens.shape[0]
        device = tokens.device
        tau = torch.arange(self.n_frame, device=device, dtype=torch.float32)
        # center=True windows: frame centres spaced by hop along the padded axis
        time_emb = self.time_proj(sinusoidal_time(tau * self.hop, self.freq_emb.shape[-1]))
        t_vec = self.diff_emb(t.clamp(0, self.n_steps - 1))
        query = (
            self.freq_emb[None, :, None, :]
            + self.frame_emb[None, None, :, :]
            + time_emb[None, None, :, :]
            + t_vec[:, None, None, :]
        )
        query = query.reshape(batch, self.n_freq * self.n_frame, -1)
        cell_h = self.cell_attn(query, tokens, memory_key_padding_mask=pad)
        raw = self.cell_head(cell_h).view(batch, self.n_freq, self.n_frame, 3)
        gate = torch.sigmoid(self.gate_head(cell_h)).view(batch, self.n_freq, self.n_frame)
        scale = 1.0 + self.scale_gain * torch.tanh(raw[..., 0])
        shift_r = self.shift_gain * torch.tanh(raw[..., 1]) * gate
        shift_i = self.shift_gain * torch.tanh(raw[..., 2]) * gate
        shift_i = zero_edge_imag(shift_i)
        return scale, shift_r, shift_i


def apply_cell_affine(spec: torch.Tensor, scale: torch.Tensor, shift_r: torch.Tensor, shift_i: torch.Tensor) -> torch.Tensor:
    real = scale * spec.real + shift_r
    imag = zero_edge_imag(scale * spec.imag + shift_i)
    return torch.complex(real, imag)


class ParallelBlock(nn.Module):
    """Self-attention on each quadrature, then interactive feed-forward."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm_r = nn.LayerNorm(d_model)
        self.norm_i = nn.LayerNorm(d_model)
        self.attn_r = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.attn_i = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(2 * d_model)
        self.ff = nn.Sequential(nn.Linear(2 * d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, 2 * d_model))

    def forward(self, real: torch.Tensor, imag: torch.Tensor, imag_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        query_r = self.norm_r(real)
        mixed_r, _ = self.attn_r(query_r, query_r, query_r, need_weights=False)
        real = real + mixed_r
        query_i = self.norm_i(imag)
        mixed_i, _ = self.attn_i(query_i, query_i, query_i, key_padding_mask=imag_pad, need_weights=False)
        imag = imag + mixed_i
        joint = self.ff(self.norm_ff(torch.cat([real, imag], dim=-1)))
        delta_r, delta_i = joint.chunk(2, dim=-1)
        return real + delta_r, imag + delta_i


class _STFTBranchBase(nn.Module):
    """Shared Qwen + CellAffine + dual-branch stack."""

    scheme: str = "C?"

    def __init__(
        self,
        qwen_path: str,
        length: int = 128,
        n_fft: int = 32,
        hop: int = 4,
        d_model: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        n_steps: int = 50,
    ):
        super().__init__()
        self.cfg = STFTConfig(length, n_fft, hop)
        self.caption = QwenTokenEncoder(qwen_path, d_model)
        self.affine = CellAffine(d_model, self.cfg.n_freq, self.cfg.n_frame, n_steps, n_heads, hop=hop)
        self.freq_emb = nn.Parameter(torch.randn(self.cfg.n_freq, d_model) * 0.02)
        self.frame_emb = nn.Parameter(torch.randn(self.cfg.n_frame, d_model) * 0.02)
        self.diff = nn.Embedding(n_steps, d_model)
        self.in_r = nn.Linear(1, d_model)
        self.in_i = nn.Linear(1, d_model)
        self.blocks = nn.ModuleList(ParallelBlock(d_model, n_heads) for _ in range(n_layers))
        self.out_r = nn.Linear(d_model, 1)
        self.out_i = nn.Linear(d_model, 1)
        nn.init.zeros_(self.out_r.weight)
        nn.init.zeros_(self.out_r.bias)
        nn.init.zeros_(self.out_i.weight)
        nn.init.zeros_(self.out_i.bias)
        self.register_buffer("window", make_window(n_fft, torch.device("cpu"), torch.float32), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.caption.model.eval()
        return self

    def _imag_pad(self, batch: int, device: torch.device) -> torch.Tensor:
        pad = torch.zeros(batch, self.cfg.n_freq * self.cfg.n_frame, dtype=torch.bool, device=device)
        pad = pad.view(batch, self.cfg.n_freq, self.cfg.n_frame)
        pad[:, 0, :] = True
        pad[:, -1, :] = True
        return pad.view(batch, -1)

    def _embed(self, grid: torch.Tensor, proj: nn.Linear, t: torch.Tensor) -> torch.Tensor:
        batch = grid.shape[0]
        hidden = proj(grid.unsqueeze(-1))
        hidden = hidden + self.freq_emb[None, :, None, :]
        hidden = hidden + self.frame_emb[None, None, :, :]
        hidden = hidden + self.diff(t)[:, None, None, :]
        return hidden.reshape(batch, self.cfg.n_freq * self.cfg.n_frame, -1)

    def predict_spec_noise(self, canvas: torch.Tensor, t: torch.Tensor, captions: list[str]) -> torch.Tensor:
        """Affine canvas (B,F,T complex) -> predicted spectral noise (B,F,T complex)."""
        tokens, pad = self.caption(captions)
        scale, shift_r, shift_i = self.affine(tokens, pad, t)
        canvas = apply_cell_affine(canvas, scale, shift_r, shift_i)
        real = self._embed(canvas.real, self.in_r, t)
        imag = self._embed(canvas.imag, self.in_i, t)
        imag_pad = self._imag_pad(canvas.shape[0], canvas.device)
        for block in self.blocks:
            real, imag = block(real, imag, imag_pad)
        pred_r = self.out_r(real).view(canvas.shape[0], self.cfg.n_freq, self.cfg.n_frame)
        pred_i = zero_edge_imag(self.out_i(imag).view(canvas.shape[0], self.cfg.n_freq, self.cfg.n_frame))
        return torch.complex(pred_r, pred_i)


class C1TimeDomainDenoiser(_STFTBranchBase):
    """C1: diffuse in time; affine on STFT(x_t); predict time-domain noise via ISTFT."""

    scheme = "C1"

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, captions: list[str]) -> torch.Tensor:
        window = self.window.to(device=x_t.device, dtype=x_t.dtype)
        spec_eps = self.predict_spec_noise(stft_coeff(x_t, window, self.cfg), t, captions)
        return istft_coeff(spec_eps, window, self.cfg)

    def losses(self, x_t: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, captions: list[str]):
        pred = self.forward(x_t, t, captions)
        loss = F.mse_loss(pred, eps)
        return loss, {"noise": float(loss.detach())}


class C2SpectralDenoiser(_STFTBranchBase):
    """C2: diffuse on STFT cells; affine + dual-branch predict spectral noise."""

    scheme = "C2"

    def forward_spec(self, y_t: torch.Tensor, t: torch.Tensor, captions: list[str]) -> torch.Tensor:
        return self.predict_spec_noise(y_t, t, captions)

    def losses(self, y_t: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, captions: list[str]):
        pred = self.forward_spec(y_t, t, captions)
        loss_r = F.mse_loss(pred.real, eps.real)
        loss_i = F.mse_loss(pred.imag, eps.imag)
        loss = loss_r + loss_i
        return loss, {"noise": float(loss.detach()), "noise_r": float(loss_r.detach()), "noise_i": float(loss_i.detach())}

    def decode_series(self, spec: torch.Tensor) -> torch.Tensor:
        window = self.window.to(device=spec.device, dtype=spec.real.dtype)
        return istft_coeff(spec, window, self.cfg)


# Back-compat name used by older scripts (C1).
STFTSpaceDenoiser = C1TimeDomainDenoiser
