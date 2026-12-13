"""2D Complex-Affine Extreme Injector (Pi_psi) for Frozen Text-to-TS Hosts.

Combines:
  - Per-bin normalized mid/high-frequency STFT state S_ev(x0_hat) + low-freq context
  - 3 x (2D Conv(5,3) + AdaGN(t) + Full-Res Masked 2D-to-Text Cross-Attention)
  - Three physics-grounded heads:
      1) Gated erasure rho(f, tau)
      2) Differentiable conv_transpose1d prototype-kernel stamping with sub-frame phase shift
         and dual-threshold gain gamma_s (theta_vis <= gamma_s < theta_ext for sub, >= theta_ext for ext)
      3) Zero-initialized bounded complex residual delta_B_res
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from plugin.stft_utils import N_FFT, N_FRAME, N_FREQ, istft_1d, make_hann, stft_1d, zero_edge_imag
from synthex.generator import THETA_EXT, THETA_VIS


class AdaGN(nn.Module):
    def __init__(self, c: int, t_dim: int, groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, c, affine=False)
        self.proj = nn.Linear(t_dim, c * 2)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(t_emb).chunk(2, dim=-1)
        return self.norm(x) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class TFConvBlock(nn.Module):
    """Asymmetric 2D Time-Frequency ConvBlock (kernel 5x3) with diffusion step AdaGN."""

    def __init__(self, c: int, t_dim: int):
        super().__init__()
        self.ada1 = AdaGN(c, t_dim)
        self.conv1 = nn.Conv2d(c, c, kernel_size=(5, 3), padding=(2, 1))
        self.ada2 = AdaGN(c, t_dim)
        self.conv2 = nn.Conv2d(c, c, kernel_size=(3, 3), padding=(1, 1))

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.ada1(x, t_emb)))
        h = self.conv2(F.gelu(self.ada2(h, t_emb)))
        return x + h


class FullResCrossAttn2D(nn.Module):
    """Full-resolution 2D (15x33) to Text Token Cross-Attention (zero-init output)."""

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
        q = self.norm_q(feat).flatten(2).transpose(1, 2)  # (B, F_ev*T, C)
        kv = self.norm_kv(txt_tokens)
        out, _ = self.attn(q, kv, kv, key_padding_mask=txt_pad, need_weights=False)
        out = self.out_proj(out).transpose(1, 2).view(B, C, F_ev, T)
        return feat + out


class ExtremeAffinePlugin(nn.Module):
    """Lightweight plug-and-play frequency-domain extreme injector Pi_psi."""

    def __init__(
        self,
        vocab_size: int,
        kernels_real: np.ndarray,
        kernels_imag: np.ndarray,
        bin_std: np.ndarray,
        d_model: int = 64,
        n_steps: int = 50,
        txt_in_dim: int = 0,
        kernel_pol: np.ndarray | None = None,
        use_pos_refine: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_freq_ev = N_FREQ - 2  # 15 (f=2..16)
        self.n_frame = N_FRAME       # 33
        self.n_kernels = kernels_real.shape[0]
        self.w_loc = kernels_real.shape[-1]  # 9

        # Note: kernels from scipy_stft are unnormalized; convert to torch.stft(normalized=True) scale
        # by testing/re-normalizing on the fly during buffer registration!
        k_complex = torch.complex(
            torch.from_numpy(kernels_real.astype(np.float32)),
            torch.from_numpy(kernels_imag.astype(np.float32)),
        )
        # Re-normalize each kernel under torch's normalized=True istft_1d so max|ISTFT(P_k)| == 1.0
        win = make_hann(torch.device("cpu"))
        half_w = self.w_loc // 2
        for k in range(self.n_kernels):
            canvas = torch.zeros(1, N_FREQ, N_FRAME, dtype=torch.complex64)
            canvas[0, 2:, 16 - half_w : 16 + half_w + 1] = k_complex[k]
            wav = istft_1d(canvas, win)
            pk = float(wav.abs().max().clamp_min(1e-6))
            k_complex[k] = k_complex[k] / pk

        self.register_buffer("kernels_r", k_complex.real)  # (K, 15, 9)
        self.register_buffer("kernels_i", k_complex.imag)  # (K, 15, 9)
        if kernel_pol is not None:
            k_pol = torch.from_numpy(kernel_pol.astype(np.int64))
        else:
            k_pol = torch.tensor([1 if (i // 2) % 2 == 0 else -1 for i in range(self.n_kernels)], dtype=torch.long)
        self.register_buffer("kernel_pol", k_pol)
        self.register_buffer("bin_std", torch.from_numpy(bin_std.astype(np.float32)).view(1, self.n_freq_ev, 1))

        # Normalized frequency bins f=2..16 for sub-frame phase shift exp(-j 2pi f dt / N_FFT)
        f_idx = torch.arange(2, N_FREQ, dtype=torch.float32).view(1, self.n_freq_ev, 1)
        self.register_buffer("f_idx", f_idx)

        # Coordinate grids (1, 2, 15, 33)
        f_coord = torch.linspace(-1.0, 1.0, self.n_freq_ev).view(1, 1, self.n_freq_ev, 1).expand(1, 1, self.n_freq_ev, N_FRAME)
        t_coord = torch.linspace(-1.0, 1.0, N_FRAME).view(1, 1, 1, N_FRAME).expand(1, 1, self.n_freq_ev, N_FRAME)
        self.register_buffer("coords", torch.cat([f_coord, t_coord], dim=1))

        # Dedicated text encoder (closed-vocab Transformer OR frozen pretrained adapter)
        self.txt_in_dim = int(txt_in_dim)
        if self.txt_in_dim > 0:
            self.txt_adapter = nn.Sequential(
                nn.Linear(self.txt_in_dim, 256),
                nn.LayerNorm(256),
                nn.LeakyReLU(0.2),
                nn.Linear(256, d_model),
            )
        else:
            self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.txt_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.0, batch_first=True, norm_first=True, activation="gelu"
            )
            self.txt_enc = nn.TransformerEncoder(enc_layer, num_layers=2)

        # Diffusion step embedding
        self.step_emb = nn.Sequential(
            nn.Embedding(n_steps, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # 2D Time-Frequency Backbone: input 8 channels -> d_model
        self.in_conv = nn.Conv2d(8, d_model, kernel_size=3, padding=1)
        self.block1 = TFConvBlock(d_model, d_model)
        self.attn1 = FullResCrossAttn2D(d_model, d_model, n_heads=4)
        self.block2 = TFConvBlock(d_model, d_model)
        self.attn2 = FullResCrossAttn2D(d_model, d_model, n_heads=4)
        self.block3 = TFConvBlock(d_model, d_model)

        # Head 1: Gated erasure rho(f, tau) in (0, 1), cold-started near 0
        self.erasure_head = nn.Conv2d(d_model, 1, kernel_size=1)
        nn.init.zeros_(self.erasure_head.weight)
        nn.init.constant_(self.erasure_head.bias, -2.5)

        # Head 2: Per-segment kernel addressing, mixing, sub-frame phase, and dual-threshold gain
        self.use_pos_refine = bool(use_pos_refine)
        self.addr_conv = nn.Conv1d(d_model, 1, kernel_size=3, padding=1)
        if self.use_pos_refine:
            self.pos_prior_head = nn.Conv1d(3, 1, kernel_size=5, padding=2)
            nn.init.zeros_(self.pos_prior_head.weight)
            nn.init.zeros_(self.pos_prior_head.bias)
        self.seg_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.kernel_logits = nn.Linear(d_model, self.n_kernels)
        self.phase_head = nn.Linear(d_model, 1)
        self.gain_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.phase_head.weight)
        nn.init.zeros_(self.phase_head.bias)

        # Head 3: Zero-init bounded fine complex residual
        self.res_head = nn.Conv2d(d_model, 2, kernel_size=1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def _gain_from_regime(self, z: torch.Tensor, regime: torch.Tensor) -> torch.Tensor:
        """Map unconstrained scalar z (B, 3) to physical prominence gamma_s (B, 3)."""
        g_sub = THETA_VIS + (THETA_EXT - 0.10 - THETA_VIS) * torch.sigmoid(z)
        g_ext = THETA_EXT + 0.15 + F.softplus(z)
        g_unspec = THETA_VIS + F.softplus(z)
        out = torch.where(regime == 1, g_sub, g_unspec)
        out = torch.where(regime == 2, g_ext, out)
        return out

    def forward(
        self,
        x0_hat: torch.Tensor,
        t: torch.Tensor,
        txt_ids: torch.Tensor,
        txt_mask: torch.Tensor,
        intent: Dict[str, torch.Tensor],
        g_time: torch.Tensor | float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x0_hat: (B, 128) host clean estimate at step t
            t: (B,) diffusion step
            txt_ids: (B, M), txt_mask: (B, M) bool
            intent: dict from parse_batch_intents
            g_time: scalar or (B,) gate in [0, 1]
        """
        B = x0_hat.shape[0]
        device = x0_hat.device
        win = make_hann(device, x0_hat.dtype)
        S = stft_1d(x0_hat, win)  # (B, 17, 33) complex
        S_ev = S[:, 2:, :]        # (B, 15, 33)

        # Low-freq context (f=0 real, f=1 real & imag) broadcast to (B, 3, 15, 33)
        lf = torch.stack([S[:, 0, :].real, S[:, 1, :].real, S[:, 1, :].imag], dim=1)
        lf = lf.unsqueeze(2).expand(-1, -1, self.n_freq_ev, -1) / 3.0

        # Per-bin normalized mid/high-freq spectrum
        sr = (S_ev.real / self.bin_std).unsqueeze(1)
        si = (S_ev.imag / self.bin_std).unsqueeze(1)
        m_seg = intent["frame_mask"].view(B, 1, 1, N_FRAME).expand(-1, 1, self.n_freq_ev, -1)
        coords = self.coords.expand(B, -1, -1, -1)

        inp = torch.cat([sr, si, lf, m_seg, coords], dim=1)  # (B, 8, 15, 33)

        # Text encoding
        txt_pad = ~txt_mask
        if self.txt_in_dim > 0:
            txt_h = self.txt_adapter(txt_ids.float())
        else:
            txt_h = self.tok_emb(txt_ids) + self.txt_pos[:, : txt_ids.shape[1], :]
            txt_h = self.txt_enc(txt_h, src_key_padding_mask=txt_pad)

        t_vec = self.step_emb(t.clamp(0, 49))
        feat = self.in_conv(inp)
        feat = self.block1(feat, t_vec)
        feat = self.attn1(feat, txt_h, txt_pad)
        feat = self.block2(feat, t_vec)
        feat = self.attn2(feat, txt_h, txt_pad)
        feat = self.block3(feat, t_vec)

        # 1) Erasure rho in (0, 1)
        rho = torch.sigmoid(self.erasure_head(feat)).squeeze(1)  # (B, 15, 33)

        # 2) Per-segment differentiable prototype stamping
        f_frm = feat.mean(dim=2)  # (B, C, 33)
        addr_scores = self.addr_conv(f_frm).squeeze(1)  # (B, 33)
        if self.use_pos_refine:
            # Host-context energy & low-freq curvature cues (B, 3, 33)
            ev_e = (S_ev.abs() / self.bin_std).mean(dim=1)  # (B, 33)
            lf_mag = S[:, 1, :].abs()
            lf_diff = F.pad((lf_mag[:, 1:] - lf_mag[:, :-1]).abs(), (1, 0))
            ctx_pos = torch.stack([ev_e, lf_mag, lf_diff], dim=1)
            addr_scores = addr_scores + self.pos_prior_head(ctx_pos).squeeze(1)

        seg_masks = intent["seg_frame_masks"]  # (3, 33)
        seg_active = intent["seg_active"]      # (B, 3)
        seg_regime = intent["seg_regime"]      # (B, 3)
        seg_polarity = intent["seg_polarity"]  # (B, 3)

        proto_r = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
        proto_i = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
        gamma_list = []
        addr_logits_list = []

        # Kernel stack as (K, 15, 9)
        half_w = self.w_loc // 2
        for s in range(3):
            sm = seg_masks[s]  # (33,)
            # Softmax addressing strictly inside segment s
            logits_s = addr_scores.masked_fill(sm.unsqueeze(0) < 0.1, -1e4)
            addr_logits_list.append(logits_s)
            if self.training:
                p_tau = F.softmax(logits_s / 0.15, dim=-1)  # (B, 33) sharp during training
            else:
                # Hard 1-hot frame stamp at inference so unit kernel is never smeared across frames
                idx_max = logits_s.argmax(dim=-1)
                p_tau = F.one_hot(idx_max, num_classes=N_FRAME).to(dtype=logits_s.dtype)

            # Segment-pooled feature
            h_s = (f_frm * p_tau.unsqueeze(1)).sum(dim=-1)  # (B, C)
            h_s = self.seg_mlp(h_s)

            k_logits = self.kernel_logits(h_s)
            # Hard polarity mask: +1 only picks +1 kernels, -1 only picks -1 kernels
            pol_match = (self.kernel_pol.unsqueeze(0) == seg_polarity[:, s].unsqueeze(1))
            k_logits = k_logits.masked_fill(~pol_match, -1e4)
            w_k = F.softmax(k_logits, dim=-1)  # (B, K)
            dt_s = 2.0 * torch.tanh(self.phase_head(h_s)).view(B, 1, 1)  # sub-frame shift in (-2, 2)
            z_s = self.gain_head(h_s).squeeze(-1)  # (B,)
            gamma_s = self._gain_from_regime(z_s, seg_regime[:, s])  # (B,)
            gamma_list.append(gamma_s)

            # Mix kernels: (B, 15, 9)
            P_r = torch.einsum("bk,kfw->bfw", w_k, self.kernels_r)
            P_i = torch.einsum("bk,kfw->bfw", w_k, self.kernels_i)

            # Sub-frame phase rotation exp(-j * 2pi * f * dt / N_FFT)
            ang = -2.0 * math.pi * self.f_idx * dt_s / N_FFT
            cos_a, sin_a = torch.cos(ang), torch.sin(ang)
            P_rot_r = P_r * cos_a - P_i * sin_a
            P_rot_i = P_r * sin_a + P_i * cos_a

            # Scale by gamma_s * seg_active[:, s]
            amp_s = (gamma_s * seg_active[:, s]).view(B, 1, 1)
            P_rot_r = P_rot_r * amp_s
            P_rot_i = P_rot_i * amp_s

            # Differentiable stamping via grouped conv_transpose1d:
            # p_tau (1, B, 33) convolved with flipped kernel (B, 15, 9) -> (B, 15, 33)
            p_in = p_tau.unsqueeze(0)  # (1, B, 33)
            # conv_transpose1d weight shape: (in_channels=B, out_channels_per_group=15, W=9), groups=B
            stamp_r = F.conv_transpose1d(p_in, P_rot_r, padding=half_w, groups=B).squeeze(0).view(B, self.n_freq_ev, N_FRAME)
            stamp_i = F.conv_transpose1d(p_in, P_rot_i, padding=half_w, groups=B).squeeze(0).view(B, self.n_freq_ev, N_FRAME)

            proto_r = proto_r + stamp_r
            proto_i = proto_i + stamp_i

        # 3) Bounded fine complex residual (scaled by bin_std)
        res = self.res_head(feat)  # (B, 2, 15, 33)
        res_r = 0.5 * torch.tanh(res[:, 0]) * self.bin_std
        res_i = 0.5 * torch.tanh(res[:, 1]) * self.bin_std

        # Combine gates: g = g_txt * g_time
        if not torch.is_tensor(g_time):
            g_t = torch.full((B,), float(g_time), device=device)
        else:
            g_t = g_time.view(B)
        g = (intent["g_txt"] * g_t).view(B, 1, 1)
        M_ev = intent["frame_mask"].view(B, 1, N_FRAME)
        gate_map = g * M_ev

        Y_ev_r = (1.0 - gate_map * rho) * S_ev.real + gate_map * (proto_r + res_r)
        Y_ev_i = (1.0 - gate_map * rho) * S_ev.imag + gate_map * (proto_i + res_i)

        # Keep f=0, 1 completely frozen; enforce Nyquist imag=0
        Y_r = torch.cat([S[:, :2, :].real, Y_ev_r], dim=1)
        Y_i = zero_edge_imag(torch.cat([S[:, :2, :].imag, Y_ev_i], dim=1))
        Y = torch.complex(Y_r, Y_i)

        x0_tilde = istft_1d(Y, win)
        return {
            "x0_tilde": x0_tilde,
            "Y": Y,
            "Y_ev": torch.complex(Y_ev_r, Y_ev_i),
            "rho": rho,
            "gammas": torch.stack(gamma_list, dim=1),
            "addr_logits": torch.stack(addr_logits_list, dim=1),
        }
