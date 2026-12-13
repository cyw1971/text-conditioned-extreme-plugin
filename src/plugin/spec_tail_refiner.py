"""Zero-regex, host-agnostic SpecTailRefiner (post-hoc or end-to-end spectral plugin).

Takes ANY host waveform x_host (B, 128) + raw text tokens (no regex parser, no
diffusion-step loop, no t_ca/t_lock), freezes low-frequency skeleton (f <= 1),
and learns WHERE (gate), WHETHER (erasure rho), SHAPE, POLARITY, and HEIGHT
(complex residual + learnable spectral basis) directly via 2D Conv + Cross-Attention.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from plugin.stft_utils import N_FRAME, N_FREQ, istft_1d, make_hann, stft_1d, zero_edge_imag


class ResConv2D(nn.Module):
    """Asymmetric 2D Time-Frequency residual block (kernel 5x3) without step conditioning."""

    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv2d(c, c, kernel_size=(5, 3), padding=(2, 1)),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv2d(c, c, kernel_size=(3, 3), padding=(1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class CrossAttn2D(nn.Module):
    """Full-resolution 2D (15x33) to Text Token Cross-Attention."""

    def __init__(self, c: int, txt_dim: int, n_heads: int = 4):
        super().__init__()
        self.norm_q = nn.GroupNorm(8, c)
        self.norm_kv = nn.LayerNorm(txt_dim)
        self.attn = nn.MultiheadAttention(c, n_heads, kdim=txt_dim, vdim=txt_dim, batch_first=True)
        self.out_proj = nn.Linear(c, c)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, feat: torch.Tensor, txt_tokens: torch.Tensor, txt_pad: torch.Tensor) -> torch.Tensor:
        B, C, F_ev, T = feat.shape
        q = self.norm_q(feat).flatten(2).transpose(1, 2)  # (B, 495, C)
        kv = self.norm_kv(txt_tokens)
        out, _ = self.attn(q, kv, kv, key_padding_mask=txt_pad, need_weights=False)
        out = self.out_proj(out).transpose(1, 2).view(B, C, F_ev, T)
        return feat + out


class SpecTailRefiner(nn.Module):
    """Minimal, host-agnostic 2D STFT tail & local-morphology refiner."""

    def __init__(
        self,
        vocab_size: int,
        bin_std: np.ndarray,
        d_model: int = 64,
        n_basis: int = 16,
    ):
        super().__init__()
        self.n_freq_ev = N_FREQ - 2  # 15 (f=2..16)
        self.n_frame = N_FRAME       # 33
        self.register_buffer("bin_std", torch.from_numpy(bin_std.astype(np.float32)).view(1, self.n_freq_ev, 1))

        f_coord = torch.linspace(-1.0, 1.0, self.n_freq_ev).view(1, 1, self.n_freq_ev, 1).expand(1, 1, self.n_freq_ev, N_FRAME)
        t_coord = torch.linspace(-1.0, 1.0, N_FRAME).view(1, 1, 1, N_FRAME).expand(1, 1, self.n_freq_ev, N_FRAME)
        self.register_buffer("coords", torch.cat([f_coord, t_coord], dim=1))

        # Dedicated text encoder (no regex!)
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.txt_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.0, batch_first=True, norm_first=True, activation="gelu"
        )
        self.txt_enc = nn.TransformerEncoder(enc_layer, num_layers=2)

        # 7 input channels: 2 (S_ev r/i) + 3 (low-freq f=0,1 context) + 2 (f, tau coords)
        self.in_conv = nn.Conv2d(7, d_model, kernel_size=3, padding=1)
        self.b1 = ResConv2D(d_model)
        self.ca1 = CrossAttn2D(d_model, d_model, n_heads=4)
        self.b2 = ResConv2D(d_model)
        self.ca2 = CrossAttn2D(d_model, d_model, n_heads=4)
        self.b3 = ResConv2D(d_model)

        # Learned gate g(f, tau) in (0, 1): learns WHERE and WHETHER to intervene
        self.gate_head = nn.Conv2d(d_model, 1, kernel_size=1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -2.0)

        # Learned erasure rho(f, tau) in (0, 1): learns conflict replacement
        self.rho_head = nn.Conv2d(d_model, 1, kernel_size=1)
        nn.init.zeros_(self.rho_head.weight)
        nn.init.constant_(self.rho_head.bias, -1.0)

        # Learned spectral basis dictionary (15 x 9 complex) + frame-wise activation + direct residual
        self.basis_r = nn.Parameter(torch.randn(n_basis, self.n_freq_ev, 9) * 0.05)
        self.basis_i = nn.Parameter(torch.randn(n_basis, self.n_freq_ev, 9) * 0.05)
        self.basis_act = nn.Conv1d(d_model, n_basis, kernel_size=3, padding=1)
        self.res_head = nn.Conv2d(d_model, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def forward(
        self,
        x_host: torch.Tensor,
        txt_ids: torch.Tensor,
        txt_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B = x_host.shape[0]
        device = x_host.device
        win = make_hann(device, x_host.dtype)
        S = stft_1d(x_host, win)  # (B, 17, 33)
        S_ev = S[:, 2:, :]        # (B, 15, 33)

        lf = torch.stack([S[:, 0, :].real, S[:, 1, :].real, S[:, 1, :].imag], dim=1)
        lf = lf.unsqueeze(2).expand(-1, -1, self.n_freq_ev, -1) / 3.0
        sr = (S_ev.real / self.bin_std).unsqueeze(1)
        si = (S_ev.imag / self.bin_std).unsqueeze(1)
        coords = self.coords.expand(B, -1, -1, -1)

        inp = torch.cat([sr, si, lf, coords], dim=1)  # (B, 7, 15, 33)

        txt_h = self.tok_emb(txt_ids) + self.txt_pos[:, : txt_ids.shape[1], :]
        txt_pad = ~txt_mask
        txt_h = self.txt_enc(txt_h, src_key_padding_mask=txt_pad)

        feat = self.in_conv(inp)
        feat = self.b1(feat)
        feat = self.ca1(feat, txt_h, txt_pad)
        feat = self.b2(feat)
        feat = self.ca2(feat, txt_h, txt_pad)
        feat = self.b3(feat)

        gate = torch.sigmoid(self.gate_head(feat)).squeeze(1)  # (B, 15, 33)
        rho = torch.sigmoid(self.rho_head(feat)).squeeze(1)    # (B, 15, 33)

        # Learnable spectral basis stamping over frames
        f_frm = feat.mean(dim=2)  # (B, C, 33)
        act = self.basis_act(f_frm)  # (B, K, 33)
        # Transpose-convolve basis (K, 15, 9) over act (B, K, 33) -> (B, 15, 33)
        stamp_r = F.conv_transpose1d(act, self.basis_r, padding=4)
        stamp_i = F.conv_transpose1d(act, self.basis_i, padding=4)

        res = self.res_head(feat)
        delta_r = (stamp_r + res[:, 0]) * self.bin_std
        delta_i = (stamp_i + res[:, 1]) * self.bin_std

        Y_ev_r = (1.0 - gate * rho) * S_ev.real + gate * delta_r
        Y_ev_i = (1.0 - gate * rho) * S_ev.imag + gate * delta_i

        Y_r = torch.cat([S[:, :2, :].real, Y_ev_r], dim=1)
        Y_i = zero_edge_imag(torch.cat([S[:, :2, :].imag, Y_ev_i], dim=1))
        Y = torch.complex(Y_r, Y_i)
        x_out = istft_1d(Y, win)

        return {"x_out": x_out, "Y": Y, "Y_ev": torch.complex(Y_ev_r, Y_ev_i), "gate": gate}
