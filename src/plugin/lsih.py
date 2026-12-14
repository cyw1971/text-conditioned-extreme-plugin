"""Learnable Semantic Intent Head (LSIH) replacing hard regex text_parser.py.

Supports two modes via `mode`:
  - `segment`: configurable `n_segments` (e.g. 3, 4, ...) learnable queries via Cross-Attention
               over projected pretrained text tokens E in (B, L, d_model).
  - `frame`:   continuous frame-level gating directly on all STFT frames (T = 33),
               eliminating any fixed segment partition assumption.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from plugin.stft_utils import N_FRAME


def make_segment_frame_masks(n_segments: int, n_frames: int = N_FRAME, taper: int = 1) -> torch.Tensor:
    """Create evenly partitioned soft masks (n_segments, n_frames) summing near 1."""
    masks = torch.zeros(n_segments, n_frames, dtype=torch.float32)
    edges = [int(round(i * n_frames / n_segments)) for i in range(n_segments + 1)]
    for s in range(n_segments):
        lo, hi = edges[s], max(edges[s] + 1, edges[s + 1])
        masks[s, lo:hi] = 1.0
        if taper > 0:
            if lo > 0:
                masks[s, max(0, lo - taper) : lo] = 0.5
            if hi < n_frames:
                masks[s, hi : min(n_frames, hi + taper)] = 0.5
    return masks


class LearnableSemanticIntentHead(nn.Module):
    """Lightweight (<40K params) differentiable intent predictor over text token embeddings."""

    def __init__(
        self,
        d_model: int = 64,
        mode: str = "segment",
        n_segments: int = 3,
        n_frames: int = N_FRAME,
        n_heads: int = 4,
        use_host_cue: bool = False,
        host_in_dim: int = 3,
    ):
        super().__init__()
        if mode not in ("segment", "frame", "gaussian"):
            raise ValueError(f"Unsupported LSIH mode: {mode}")
        self.d_model = d_model
        self.mode = mode
        self.n_segments = n_segments
        self.n_frames = n_frames
        self.use_host_cue = bool(use_host_cue)

        # Global attention pooling for g_txt
        self.cls_q = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cls_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.g_txt_head = nn.Linear(d_model, 1)

        # Position queries: S segments, Q gaussian event slots, or T=33 continuous STFT frames
        n_q = n_segments if mode in ("segment", "gaussian") else n_frames
        self.pos_q = nn.Parameter(torch.randn(1, n_q, d_model) * 0.02)
        self.pos_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.pos_norm = nn.LayerNorm(d_model)
        self.pos_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        if mode == "frame":
            # Light temporal smoothing along STFT frames
            self.frame_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)

        self.active_head = nn.Linear(d_model, 1)
        self.regime_head = nn.Linear(d_model, 3)  # none / sub / ext
        self.pol_head = nn.Linear(d_model, 1)     # P(pol == +1)

        if mode == "segment":
            self.register_buffer("seg_frame_masks", make_segment_frame_masks(n_segments, n_frames))
        elif mode == "gaussian":
            # Learnable Gaussian Event Queries (center mu_q, width sigma_q)
            # Initialized evenly at (q + 0.5)/Q with width ~1/(2Q), free to shift & stretch
            init_mu = torch.tensor([(q + 0.5) / n_segments for q in range(n_segments)], dtype=torch.float32)
            init_mu_logit = torch.log(init_mu / (1.0 - init_mu))
            init_sig = 1.0 / (2.0 * n_segments)
            init_sig_raw = math.log(math.expm1(init_sig))
            self.register_buffer("init_mu_logit", init_mu_logit)
            self.register_buffer("init_sig_raw", torch.full((n_segments,), init_sig_raw, dtype=torch.float32))
            self.register_buffer("tau_grid", torch.linspace(0.0, 1.0, n_frames, dtype=torch.float32))
            self.gauss_head = nn.Linear(d_model, 2)
            nn.init.zeros_(self.gauss_head.weight)
            nn.init.zeros_(self.gauss_head.bias)

        if self.use_host_cue:
            # Per-frame host STFT cues [ev_e, lf_mag, lf_diff] -> gated residual on pos_q
            self.host_enc = nn.Sequential(
                nn.Conv1d(host_in_dim, d_model, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            )
            self.host_proj = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.host_proj.weight)
            nn.init.zeros_(self.host_proj.bias)

    def forward(
        self,
        txt_h: torch.Tensor,
        txt_pad: torch.Tensor,
        host_ctx: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Args:
            txt_h: (B, L, d_model) projected text tokens
            txt_pad: (B, L) bool, True where padded
            host_ctx: optional (B, 3, N_FRAME) per-frame host STFT summary
        """
        B = txt_h.shape[0]
        # Global gate (pure text-driven: already highly accurate on both morph & non-morph text)
        q_cls = self.cls_q.expand(B, -1, -1)
        h_cls, _ = self.cls_attn(q_cls, txt_h, txt_h, key_padding_mask=txt_pad, need_weights=False)
        g_txt_logit = self.g_txt_head(h_cls.squeeze(1)).squeeze(-1)  # (B,)
        g_txt_prob = torch.sigmoid(g_txt_logit)

        # Segment or frame queries, optionally fused with host STFT cues
        q_pos = self.pos_q.expand(B, -1, -1)
        if self.use_host_cue and host_ctx is not None:
            h_host = self.host_enc(host_ctx).transpose(1, 2)  # (B, N_FRAME, C)
            if self.mode == "segment":
                w = self.seg_frame_masks / self.seg_frame_masks.sum(dim=-1, keepdim=True).clamp_min(1e-4)
                h_pos_host = torch.einsum("sf,bfc->bsc", w, h_host)
            else:
                h_pos_host = h_host
            q_pos = q_pos + self.host_proj(h_pos_host)
        u, _ = self.pos_attn(q_pos, txt_h, txt_h, key_padding_mask=txt_pad, need_weights=False)
        u = self.pos_mlp(self.pos_norm(u + q_pos))  # (B, n_q, C)
        if self.mode == "frame":
            u = u + F.gelu(self.frame_conv(u.transpose(1, 2))).transpose(1, 2)

        active_logit = self.active_head(u).squeeze(-1)          # (B, n_q)
        active_prob = torch.sigmoid(active_logit)               # (B, n_q)
        regime_logits = self.regime_head(u)                     # (B, n_q, 3)
        regime_probs = F.softmax(regime_logits, dim=-1)         # (B, n_q, 3)
        pol_logit = self.pol_head(u).squeeze(-1)                # (B, n_q)
        pol_prob = torch.sigmoid(pol_logit)                     # (B, n_q)

        mu_q = None
        sigma_q = None
        if self.mode == "segment":
            # Combine soft segment probabilities into frame mask (B, 33)
            frame_mask = torch.einsum("bs,sf->bf", active_prob, self.seg_frame_masks).clamp(0.0, 1.0)
            seg_masks = self.seg_frame_masks
        elif self.mode == "gaussian":
            g_params = self.gauss_head(u)  # (B, Q, 2)
            mu_q = torch.sigmoid(self.init_mu_logit.unsqueeze(0) + g_params[:, :, 0])              # (B, Q) in (0,1)
            sigma_q = F.softplus(self.init_sig_raw.unsqueeze(0) + g_params[:, :, 1]).clamp(0.05, 0.22)  # (B, Q)
            tau = self.tau_grid.view(1, 1, self.n_frames)
            seg_masks = torch.exp(-0.5 * ((tau - mu_q.unsqueeze(-1)) / sigma_q.unsqueeze(-1)) ** 2)  # (B, Q, 33)
            frame_mask = (active_prob.unsqueeze(-1) * seg_masks).amax(dim=1).clamp(0.0, 1.0)       # (B, 33)
        else:
            frame_mask = active_prob.clamp(0.0, 1.0)
            seg_masks = None

        return {
            "g_txt_logit": g_txt_logit,
            "g_txt_prob": g_txt_prob,
            "active_logit": active_logit,
            "active_prob": active_prob,
            "regime_logits": regime_logits,
            "regime_probs": regime_probs,
            "pol_logit": pol_logit,
            "pol_prob": pol_prob,
            "frame_mask": frame_mask,
            "seg_frame_masks": seg_masks,
            "mu": mu_q,
            "sigma": sigma_q,
        }


def build_lsih_targets(
    meta: dict,
    indices: np.ndarray,
    mode: str,
    n_segments: int,
    n_frames: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Build waveform-grounded supervision targets from meta_gt.npz (zero caption regex)."""
    B = len(indices)
    valid = meta["ev_valid"][indices]
    centers = meta["ev_center"][indices]
    ts_arr = meta["ev_ts"][indices]
    te_arr = meta["ev_te"][indices]
    regs = meta["ev_regime"][indices]
    pols = meta["ev_polarity"][indices]

    g_gt = torch.zeros(B, device=device)
    mu_gt = None
    sigma_gt = None
    if mode in ("segment", "gaussian"):
        a_gt = torch.zeros(B, n_segments, device=device)
        r_gt = torch.zeros(B, n_segments, dtype=torch.long, device=device)
        p_gt = torch.ones(B, n_segments, device=device)
        if mode == "gaussian":
            mu_gt = torch.zeros(B, n_segments, device=device)
            sigma_gt = torch.full((B, n_segments), 1.0 / (2.0 * n_segments), device=device)
        for b in range(B):
            for j in range(valid.shape[1]):
                if not valid[b, j]:
                    continue
                g_gt[b] = 1.0
                c = int(centers[b, j])
                s = min(n_segments - 1, int(c * n_segments / 128.0))
                a_gt[b, s] = 1.0
                r_gt[b, s] = int(regs[b, j])  # 1=sub, 2=ext
                p_gt[b, s] = 1.0 if int(pols[b, j]) > 0 else 0.0
                if mode == "gaussian":
                    mu_gt[b, s] = max(0.0, min(1.0, c / 128.0))
                    hw = max(4.0, float(te_arr[b, j] - ts_arr[b, j]) * 0.5)
                    sigma_gt[b, s] = max(0.05, min(0.22, hw / 128.0))
    else:
        a_gt = torch.zeros(B, n_frames, device=device)
        r_gt = torch.zeros(B, n_frames, dtype=torch.long, device=device)
        p_gt = torch.ones(B, n_frames, device=device)
        for b in range(B):
            for j in range(valid.shape[1]):
                if not valid[b, j]:
                    continue
                g_gt[b] = 1.0
                f_lo = max(0, int(ts_arr[b, j]) // 4)
                f_hi = min(n_frames, int(math.ceil(te_arr[b, j] / 4.0)) + 1)
                a_gt[b, f_lo:f_hi] = 1.0
                r_gt[b, f_lo:f_hi] = int(regs[b, j])
                p_gt[b, f_lo:f_hi] = 1.0 if int(pols[b, j]) > 0 else 0.0

    out = {"g_gt": g_gt, "a_gt": a_gt, "r_gt": r_gt, "p_gt": p_gt}
    if mu_gt is not None:
        out["mu_gt"] = mu_gt
        out["sigma_gt"] = sigma_gt
    return out


def lsih_intent_loss(pred: Dict[str, torch.Tensor], tgt: Dict[str, torch.Tensor]) -> torch.Tensor:
    l_g = F.binary_cross_entropy_with_logits(pred["g_txt_logit"], tgt["g_gt"])
    l_a = F.binary_cross_entropy_with_logits(pred["active_logit"], tgt["a_gt"])
    l_r = F.cross_entropy(pred["regime_logits"].reshape(-1, 3), tgt["r_gt"].reshape(-1))
    act_mask = tgt["a_gt"]
    l_p = (F.binary_cross_entropy_with_logits(pred["pol_logit"], tgt["p_gt"], reduction="none") * act_mask).sum() / act_mask.sum().clamp_min(1.0)
    loss = l_g + l_a + l_r + 0.5 * l_p
    if pred.get("mu") is not None and "mu_gt" in tgt:
        l_mu = (F.smooth_l1_loss(pred["mu"], tgt["mu_gt"], reduction="none") * act_mask).sum() / act_mask.sum().clamp_min(1.0)
        l_sig = (F.smooth_l1_loss(pred["sigma"], tgt["sigma_gt"], reduction="none") * act_mask).sum() / act_mask.sum().clamp_min(1.0)
        loss = loss + 1.0 * l_mu + 0.5 * l_sig
    return loss
