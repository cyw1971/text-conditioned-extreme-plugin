"""Paired sentences for the public synth-u release.

The release only stores trend type, trend direction, and season cycles.
VerbalTS also writes shapelet and high-frequency sentences, and those fields
are not in this file. The time, scale, and energy words are taken from the
sparse event of each window so the text has a frequency-side target.
"""

from __future__ import annotations

import torch

TRENDS = ("linear", "quadratic", "exponential", "logistic")
DIRECTIONS = ("up", "down")
CYCLES = ("0", "1", "2", "4")
TIME_WORDS = ("beginning", "early", "late", "end")
SCALE_WORDS = ("fine", "mid", "coarse")
LEVEL_WORDS = ("low", "high")
VOCAB = (
    "trend",
    "direction",
    "season",
    "time",
    "scale",
    "energy",
    *TRENDS,
    *DIRECTIONS,
    *CYCLES,
    *TIME_WORDS,
    *SCALE_WORDS,
    *LEVEL_WORDS,
)
WORD_TO_ID = {word: i for i, word in enumerate(VOCAB)}


def sentence_ids(attrs: torch.Tensor, time_bin: torch.Tensor, scale_bin: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """Twelve tokens: trend, direction, season, time, scale, energy, each with its value."""
    rows = []
    for attr, t_bin, s_bin, lev in zip(attrs.tolist(), time_bin.tolist(), scale_bin.tolist(), level.tolist()):
        words = (
            "trend",
            TRENDS[int(attr[0])],
            "direction",
            DIRECTIONS[int(attr[1])],
            "season",
            CYCLES[int(attr[2])],
            "time",
            TIME_WORDS[int(t_bin)],
            "scale",
            SCALE_WORDS[int(s_bin)],
            "energy",
            LEVEL_WORDS[int(lev)],
        )
        rows.append([WORD_TO_ID[word] for word in words])
    return torch.tensor(rows, device=attrs.device, dtype=torch.long)
