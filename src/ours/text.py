"""One token per signed extremum. Time is the sample index, not a pooled bin."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time(index: torch.Tensor, d_model: int) -> torch.Tensor:
    """Same sine-cosine basis for a query time and a wavelet-token time."""
    if d_model % 2 != 0:
        raise ValueError("d_model must be even for sinusoidal time encoding")
    half = d_model // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=index.device, dtype=torch.float32) / half)
    angle = index.float().unsqueeze(-1) * freq
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


class EventTokenizer(nn.Module):
    """Embed (time index, scale, signed amplitude, half-height width) into one vector.

    n_events is only the maximum number of extrema kept. Fewer real extrema leave
    the extra slots as a null token. Raising n_events keeps weaker peaks and valleys.
    """

    def __init__(self, n_scale: int, length: int, d_model: int, n_events: int):
        super().__init__()
        self.n_events = n_events
        self.length = length
        self.scale_emb = nn.Embedding(n_scale, d_model)
        self.cont = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.null = nn.Parameter(torch.zeros(d_model))
        self.global_proj = nn.Linear(d_model, d_model)

    def encode(
        self,
        time: torch.Tensor,
        scale: torch.Tensor,
        amp: torch.Tensor,
        width: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        tokens = sinusoidal_time(time, self.scale_emb.embedding_dim) + self.scale_emb(scale.clamp(0, self.scale_emb.num_embeddings - 1))
        tokens = tokens + self.cont(torch.stack([amp, width], dim=-1))
        return torch.where(valid.unsqueeze(-1), tokens, self.null)

    def global_emb(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        weight = valid.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1)
        return F.normalize(self.global_proj(pooled), dim=-1)

class TextTower(nn.Module):
    """Projects a frozen caption embedding into the frequency token space.

    The synth-u pack stores Qwen3-Embedding vectors of the VerbalTS captions.
    Long-CLIP is the encoder VerbalTS itself uses; this projector plays that
    role for the vectors already on disk.
    """

    def __init__(self, text_dim: int, d_model: int, n_heads: int = 4):
        super().__init__()
        del n_heads
        self.proj = nn.Sequential(nn.Linear(text_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, text_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.proj(text_raw)
        return F.normalize(hidden, dim=-1), hidden


class TextPrior(nn.Module):
    """Predict a set of extrema from a text vector: index, scale, signed amplitude, width, validity."""

    def __init__(self, d_model: int, n_events: int, length: int, n_scale: int):
        super().__init__()
        self.n_events = n_events
        self.length = length
        self.n_scale = n_scale
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_events * (length + n_scale + 3)),
        )

    def forward(self, text_emb: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.net(text_emb).view(text_emb.shape[0], self.n_events, self.length + self.n_scale + 3)
        return {
            "time_logits": raw[..., : self.length],
            "scale_logits": raw[..., self.length : self.length + self.n_scale],
            "amp": raw[..., -3],
            "width": torch.sigmoid(raw[..., -2]),
            "valid_logit": raw[..., -1],
        }

    def decode(self, fields: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "time": fields["time_logits"].argmax(dim=-1),
            "scale": fields["scale_logits"].argmax(dim=-1),
            "amp": fields["amp"],
            "width": fields["width"],
            "valid": torch.sigmoid(fields["valid_logit"]) > 0.5,
        }
