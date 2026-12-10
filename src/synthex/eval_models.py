"""Frozen evaluators for Synth-EX: CTTP/J-FTSD embedder and Multi-Condition ACCR."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from synthex.generator import (
    LENGTH,
    REGIME_EXT,
    REGIME_NONE,
    REGIME_SUB,
    SEGMENTS,
    TOPO_DOUBLE,
    TOPO_NONE,
    TOPO_PLATEAU,
    TOPO_SHARP,
    TOPO_SKEWED,
)

# 9-class segment topology x polarity:
# 0: none
# 1: sharp_peak (+1), 2: sharp_sag (-1)
# 3: skewed_peak (+1), 4: skewed_sag (-1)
# 5: double_peaks (+1), 6: double_sags (-1)
# 7: plateau_peak (+1), 8: plateau_sag (-1)
N_SEG_CLASSES = 9
SEG_CLASS_NAMES = (
    "none",
    "sharp_peak",
    "sharp_sag",
    "skewed_peak",
    "skewed_sag",
    "double_peaks",
    "double_sags",
    "plateau_peak",
    "plateau_sag",
)


def encode_seg_class(topo: int, polarity: int) -> int:
    if topo == TOPO_NONE:
        return 0
    base = {TOPO_SHARP: 1, TOPO_SKEWED: 3, TOPO_DOUBLE: 5, TOPO_PLATEAU: 7}[int(topo)]
    return base if int(polarity) > 0 else base + 1


def tokenize_text(captions: List[str], vocab: Dict[str, int] | None = None, max_len: int = 64):
    """Simple whitespace+punctuation tokenizer for Synth-EX captions."""
    rows = []
    for cap in captions:
        words = re.findall(r"[a-z0-9\-]+", str(cap).lower())
        rows.append(words[:max_len])
    if vocab is None:
        uniq = sorted({w for r in rows for w in r})
        vocab = {"<pad>": 0, "<unk>": 1}
        for w in uniq:
            vocab[w] = len(vocab)
    ids = np.zeros((len(rows), max_len), dtype=np.int64)
    mask = np.zeros((len(rows), max_len), dtype=np.bool_)
    for i, r in enumerate(rows):
        for j, w in enumerate(r):
            ids[i, j] = vocab.get(w, 1)
            mask[i, j] = True
    return ids, mask, vocab


class ResBlock1D(nn.Module):
    def __init__(self, c: int, k: int = 5, dilation: int = 1):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, k, padding=pad, dilation=dilation),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, k, padding=pad, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SynthEXCTTP(nn.Module):
    """CLIP-style Time-Series <-> Text Contrastive Embedder for CTTP, FID, and J-FTSD."""

    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden: int = 128, max_len: int = 64):
        super().__init__()
        self.ts_enc = nn.Sequential(
            nn.Conv1d(1, hidden, 5, padding=2),
            ResBlock1D(hidden, 5, 1),
            ResBlock1D(hidden, 5, 2),
            nn.Conv1d(hidden, hidden, 3, stride=2, padding=1),
            ResBlock1D(hidden, 3, 1),
            ResBlock1D(hidden, 3, 2),
        )
        self.ts_proj = nn.Linear(hidden * 2, emb_dim)

        self.tok_emb = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, hidden) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, dropout=0.1, batch_first=True, norm_first=True, activation="gelu"
        )
        self.txt_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.txt_proj = nn.Linear(hidden, emb_dim)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def get_ts_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L) or (B, L, 1) -> normalized (B, emb_dim)."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        elif x.dim() == 3 and x.shape[-1] == 1:
            x = x.permute(0, 2, 1)
        h = self.ts_enc(x)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        z = self.ts_proj(pooled)
        return F.normalize(z, dim=-1)

    def get_text_embedding(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """ids: (B, M), mask: (B, M) bool -> normalized (B, emb_dim)."""
        h = self.tok_emb(ids) + self.pos_emb[:, : ids.shape[1], :]
        h = self.txt_enc(h, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        z = self.txt_proj(pooled)
        return F.normalize(z, dim=-1)

    def forward(self, x: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor):
        z_ts = self.get_ts_embedding(x)
        z_txt = self.get_text_embedding(ids, mask)
        scale = self.logit_scale.exp().clamp(max=50.0)
        logits = scale * (z_ts @ z_txt.T)
        labels = torch.arange(x.shape[0], device=x.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        return loss, z_ts, z_txt


class SynthEXAttributeEvaluator(nn.Module):
    """Frozen multi-condition classifier for Synth-EX ACCR evaluation.

    Predicts:
      - global trend direction (2-class)
      - global seasonal cycles (4-class: 0,1,2,3)
      - per-segment 9-class (topology x polarity)
      - per-segment 3-class intensity regime (none / sub_threshold / extreme)
    """

    def __init__(self, hidden: int = 96):
        super().__init__()
        # Input channels: [raw x(t), local high-pass x(t) - smooth(x(t))]
        self.backbone = nn.Sequential(
            nn.Conv1d(2, hidden, 5, padding=2),
            ResBlock1D(hidden, 5, 1),
            ResBlock1D(hidden, 5, 2),
            ResBlock1D(hidden, 5, 4),
            ResBlock1D(hidden, 3, 1),
        )
        self.dir_head = nn.Linear(hidden * 2, 2)
        self.cyc_head = nn.Linear(hidden * 2, 4)

        # Segment head operates on pooled features inside [s, e] + local residual stats
        self.seg_topo_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, N_SEG_CLASSES),
        )
        self.seg_reg_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )

    @staticmethod
    def _make_inputs(x: torch.Tensor) -> torch.Tensor:
        """x: (B, L) -> (B, 2, L) with [raw, high_pass]."""
        if x.dim() == 3:
            x = x[..., 0]
        x_1d = x.unsqueeze(1)
        # 25-step moving average approx removes trend+slow season to expose local morphology
        smooth = F.avg_pool1d(F.pad(x_1d, (12, 12), mode="replicate"), kernel_size=25, stride=1)
        hp = x_1d - smooth
        return torch.cat([x_1d, hp], dim=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.backbone(self._make_inputs(x))  # (B, H, 128)
        g_pool = torch.cat([feat.mean(dim=-1), feat.amax(dim=-1)], dim=-1)
        dir_logits = self.dir_head(g_pool)
        cyc_logits = self.cyc_head(g_pool)

        topo_list, reg_list = [], []
        for s, e in SEGMENTS:
            seg_f = feat[:, :, s:e]
            s_pool = torch.cat([seg_f.mean(dim=-1), seg_f.amax(dim=-1)], dim=-1)
            topo_list.append(self.seg_topo_head(s_pool))
            reg_list.append(self.seg_reg_head(s_pool))

        return {
            "dir_logits": dir_logits,
            "cyc_logits": cyc_logits,
            "seg_topo_logits": torch.stack(topo_list, dim=1),  # (B, 3, 9)
            "seg_reg_logits": torch.stack(reg_list, dim=1),    # (B, 3, 3)
        }


def extract_gt_targets(meta: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Convert packed meta_gt.npz into fixed per-sample / per-segment ground-truth arrays."""
    n = meta["dir_id"].shape[0]
    seg_topo = np.zeros((n, 3), dtype=np.int64)
    seg_reg = np.zeros((n, 3), dtype=np.int64)
    seg_hide_int = np.ones((n, 3), dtype=np.bool_)

    valid = meta["ev_valid"]
    for i in range(n):
        for j in range(valid.shape[1]):
            if not valid[i, j]:
                continue
            seg = int(meta["ev_segment"][i, j])
            topo = int(meta["ev_topology"][i, j])
            pol = int(meta["ev_polarity"][i, j])
            reg = int(meta["ev_regime"][i, j])
            seg_topo[i, seg] = encode_seg_class(topo, pol)
            seg_reg[i, seg] = reg
            seg_hide_int[i, seg] = bool(meta["ev_hide_int"][i, j])

    return {
        "dir_id": meta["dir_id"].astype(np.int64),
        "cycles": meta["cycles"].astype(np.int64),
        "seg_topo": seg_topo,
        "seg_reg": seg_reg,
        "seg_hide_int": seg_hide_int,
    }
