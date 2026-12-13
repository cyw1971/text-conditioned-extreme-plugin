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
    ):
        super().__init__()
        if mode not in ("segment", "frame"):
            raise ValueError(f"Unsupported LSIH mode: {mode}")
        self.d_model = d_model
        self.mode = mode
        self.n_segments = n_segments
        self.n_frames = n_frames

        # Global attention pooling for g_txt
        self.cls_q = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cls_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.g_txt_head = nn.Linear(d_model, 1)

        # Position queries: either S segments or T=33 continuous STFT frames
        n_q = n_segments if mode == "segment" else n_frames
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

    def forward(self, txt_h: torch.Tensor, txt_pad: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Args:
            txt_h: (B, L, d_model) projected text tokens
            txt_pad: (B, L) bool, True where padded
        """
        B = txt_h.shape[0]
        # Global gate
        q_cls = self.cls_q.expand(B, -1, -1)
        h_cls, _ = self.cls_attn(q_cls, txt_h, txt_h, key_padding_mask=txt_pad, need_weights=False)
        g_txt_logit = self.g_txt_head(h_cls.squeeze(1)).squeeze(-1)  # (B,)
        g_txt_prob = torch.sigmoid(g_txt_logit)

        # Segment or frame queries
        q_pos = self.pos_q.expand(B, -1, -1)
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

        if self.mode == "segment":
            # Combine soft segment probabilities into frame mask (B, 33)
            frame_mask = torch.einsum("bs,sf->bf", active_prob, self.seg_frame_masks).clamp(0.0, 1.0)
            seg_masks = self.seg_frame_masks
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
    if mode == "segment":
        a_gt = torch.zeros(B, n_segments, device=device)
        r_gt = torch.zeros(B, n_segments, dtype=torch.long, device=device)
        p_gt = torch.ones(B, n_segments, device=device)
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

    return {"g_gt": g_gt, "a_gt": a_gt, "r_gt": r_gt, "p_gt": p_gt}


def lsih_intent_loss(pred: Dict[str, torch.Tensor], tgt: Dict[str, torch.Tensor]) -> torch.Tensor:
    l_g = F.binary_cross_entropy_with_logits(pred["g_txt_logit"], tgt["g_gt"])
    l_a = F.binary_cross_entropy_with_logits(pred["active_logit"], tgt["a_gt"])
    l_r = F.cross_entropy(pred["regime_logits"].reshape(-1, 3), tgt["r_gt"].reshape(-1))
    act_mask = tgt["a_gt"]
    l_p = (F.binary_cross_entropy_with_logits(pred["pol_logit"], tgt["p_gt"], reduction="none") * act_mask).sum() / act_mask.sum().clamp_min(1.0)
    return l_g + l_a + l_r + 0.5 * l_p
