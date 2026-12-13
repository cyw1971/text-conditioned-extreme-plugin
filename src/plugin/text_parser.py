"""Parse natural-language captions into structured extreme intent E_txt(c)."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import torch

# Segment frame ranges for L=128, n_fft=32, hop=4 (33 frames total: 0..32)
# beg [0,42] -> frames 0..10; mid [42,85] -> frames 11..21; end [85,128] -> frames 22..32
SEG_FRAME_RANGES: Tuple[Tuple[int, int], ...] = ((0, 11), (11, 22), (22, 33))

_SEG_PATTERNS = {
    0: ("at the beginning", "in the early stage", "near the start", "during the initial phase"),
    1: ("in the middle", "around the mid-section", "during the central part", "midway through"),
    2: ("at the end", "towards the end", "in the final stage", "near the tail"),
}

_EXTREME_WORDS = ("extreme", "severe", "abruptly large", "threshold-exceeding")
_SUB_WORDS = ("mild", "moderate", "normal-range", "visible yet sub-threshold")
_NO_EVENT_WORDS = ("no local spikes", "remains smooth", "no localized peaks")
_NEG_WORDS = ("sag", "dip", "drop", "plunge", "fall", "trough", "valley")


def parse_caption_intent(caption: str) -> Dict[str, object]:
    """Extract (has_extreme, seg_active[3], seg_regime[3]) from a Synth-EX caption.

    seg_regime: 0 = unspecified, 1 = sub_threshold, 2 = extreme.
    """
    low = str(caption).lower()
    if any(p in low for p in _NO_EVENT_WORDS):
        return {
            "has_extreme": 0,
            "seg_active": [0, 0, 0],
            "seg_regime": [0, 0, 0],
            "seg_polarity": [1, 1, 1],
        }

    # Split into sentences to isolate per-segment regime modifiers
    sentences = [s.strip() for s in re.split(r"[.!?]+", low) if s.strip()]
    seg_active = [0, 0, 0]
    seg_regime = [0, 0, 0]
    seg_polarity = [1, 1, 1]

    for sent in sentences:
        matched_seg = None
        for seg_idx, phrases in _SEG_PATTERNS.items():
            if any(ph in sent for ph in phrases):
                matched_seg = seg_idx
                break
        if matched_seg is None:
            continue
        seg_active[matched_seg] = 1
        if any(w in sent for w in _EXTREME_WORDS):
            seg_regime[matched_seg] = 2
        elif any(w in sent for w in _SUB_WORDS):
            seg_regime[matched_seg] = 1
        else:
            seg_regime[matched_seg] = 0
        if any(w in sent for w in _NEG_WORDS):
            seg_polarity[matched_seg] = -1
        else:
            seg_polarity[matched_seg] = 1

    has_extreme = 1 if sum(seg_active) > 0 else 0
    return {
        "has_extreme": has_extreme,
        "seg_active": seg_active,
        "seg_regime": seg_regime,
        "seg_polarity": seg_polarity,
    }


def build_segment_frame_masks(n_frames: int = 33, taper: int = 1) -> np.ndarray:
    """Return (3, n_frames) float32 soft masks with optional cosine edge taper."""
    masks = np.zeros((3, n_frames), dtype=np.float32)
    for seg_idx, (s, e) in enumerate(SEG_FRAME_RANGES):
        masks[seg_idx, s:e] = 1.0
        if taper > 0:
            if s > 0:
                masks[seg_idx, max(0, s - taper) : s] = 0.5
            if e < n_frames:
                masks[seg_idx, e : min(n_frames, e + taper)] = 0.5
    return masks


def parse_batch_intents(captions: List[str], device: torch.device) -> Dict[str, torch.Tensor]:
    """Parse a list of captions into GPU tensors."""
    has_ext = []
    seg_act = []
    seg_reg = []
    seg_pol = []
    for c in captions:
        d = parse_caption_intent(c)
        has_ext.append(d["has_extreme"])
        seg_act.append(d["seg_active"])
        seg_reg.append(d["seg_regime"])
        seg_pol.append(d["seg_polarity"])

    seg_masks_np = build_segment_frame_masks(33, taper=1)  # (3, 33)
    seg_act_t = torch.tensor(seg_act, dtype=torch.float32, device=device)  # (B, 3)
    seg_masks_t = torch.from_numpy(seg_masks_np).to(device=device)  # (3, 33)
    # Combined per-sample frame mask: max over active segments -> (B, 33)
    frame_mask = (seg_act_t.unsqueeze(-1) * seg_masks_t.unsqueeze(0)).amax(dim=1)

    return {
        "g_txt": torch.tensor(has_ext, dtype=torch.float32, device=device),  # (B,)
        "seg_active": seg_act_t,  # (B, 3)
        "seg_regime": torch.tensor(seg_reg, dtype=torch.long, device=device),  # (B, 3)
        "seg_polarity": torch.tensor(seg_pol, dtype=torch.long, device=device),  # (B, 3)
        "frame_mask": frame_mask,  # (B, 33)
        "seg_frame_masks": seg_masks_t,  # (3, 33)
    }
