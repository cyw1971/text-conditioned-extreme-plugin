"""Diffusion generator conditioned on signed extremum tokens at every layer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ours.text import EventTokenizer, TextPrior, TextTower
from step1.cwt import cwt_coeff


def contrastive_loss(freq_emb: torch.Tensor, text_emb: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = freq_emb @ text_emb.transpose(0, 1) / temperature
    target = torch.arange(freq_emb.shape[0], device=freq_emb.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.transpose(0, 1), target))


def _masked_ce(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if not bool(valid.any()):
        return logits.new_zeros(())
    return F.cross_entropy(logits[valid], target[valid])


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if not bool(valid.any()):
        return pred.new_zeros(())
    return F.mse_loss(pred[valid], target[valid])


class FreqGenerator(nn.Module):
    def __init__(
        self,
        text_dim: int,
        n_scale: int,
        n_events: int,
        length: int,
        d_model: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        n_steps: int = 40,
    ):
        super().__init__()
        self.n_events = n_events
        self.events = EventTokenizer(n_scale, length, d_model, n_events)
        self.text = TextTower(text_dim, d_model, n_heads)
        self.prior = TextPrior(d_model, n_events, length, n_scale)
        self.in_proj = nn.Linear(1, d_model)
        self.pos = nn.Embedding(length, d_model)
        self.t_emb = nn.Embedding(n_steps, d_model)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=d_model * 2,
                    dropout=0.0,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(n_layers)
            ]
        )
        self.attns = nn.ModuleList(
            [nn.MultiheadAttention(d_model, n_heads, batch_first=True) for _ in range(n_layers)]
        )
        self.out = nn.Linear(d_model, 1)

    def tokens_from_events(self, events: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.events.encode(events["time"], events["scale"], events["amp"], events["width"], events["valid"])
        return tokens, self.events.global_emb(tokens, events["valid"])

    def tokens_from_text(self, text_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        text_emb, _ = self.text(text_raw)
        decoded = self.prior.decode(self.prior(text_emb))
        tokens = self.events.encode(decoded["time"], decoded["scale"], decoded["amp"], decoded["width"], decoded["valid"])
        return tokens, text_emb, decoded

    def denoise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        tokens: torch.Tensor,
        time: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        pos = torch.arange(x_t.shape[1], device=x_t.device)
        h = self.in_proj(x_t.unsqueeze(-1)) + self.pos(pos)[None, :, :] + self.t_emb(t)[:, None, :]
        h = self._place(h, tokens, time, valid)
        pad = ~valid
        pad = pad.clone()
        pad[~valid.any(dim=1)] = False
        for block, attn in zip(self.blocks, self.attns):
            h = block(h)
            mixed, _ = attn(h, tokens, tokens, key_padding_mask=pad, need_weights=False)
            h = h + mixed
        return self.out(h).squeeze(-1)

    def _place(self, hidden: torch.Tensor, tokens: torch.Tensor, time: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, _, width = hidden.shape
        index = time.clamp(0, hidden.shape[1] - 1).unsqueeze(-1).expand(batch, time.shape[1], width)
        source = tokens * valid.unsqueeze(-1).to(tokens.dtype)
        placed = torch.zeros_like(hidden)
        placed.scatter_add_(1, index, source)
        return hidden + placed

    def losses(
        self,
        x0: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        events: dict[str, torch.Tensor],
        text_raw: torch.Tensor,
        filters: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        freq_tokens, freq_emb = self.tokens_from_events(events)
        text_emb, _ = self.text(text_raw)
        fields = self.prior(text_emb)
        valid = events["valid"]
        pred = self.denoise(x_t, t, freq_tokens.detach(), events["time"], valid)
        loss_d = F.mse_loss(pred, x0)
        gathered = self._coeff_at(cwt_coeff(pred, filters), events["scale"], events["time"])
        loss_e = _masked_mse(gathered, events["amp"], valid)
        loss_c = contrastive_loss(freq_emb, text_emb)
        loss_p = (
            _masked_ce(fields["time_logits"], events["time"], valid)
            + _masked_ce(fields["scale_logits"], events["scale"], valid)
            + _masked_mse(fields["amp"], events["amp"], valid)
            + _masked_mse(fields["width"], events["width"], valid)
            + F.binary_cross_entropy_with_logits(fields["valid_logit"], valid.float())
        )
        loss = loss_d + 0.5 * loss_e + 0.2 * loss_c + 0.2 * loss_p
        parts = {
            "denoise": float(loss_d.detach()),
            "event": float(loss_e.detach()),
            "align": float(loss_c.detach()),
            "prior": float(loss_p.detach()),
        }
        return loss, parts

    def _coeff_at(self, coeff: torch.Tensor, scale: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        batch, _, length = coeff.shape
        slots = time.shape[1]
        scale_index = scale.clamp(0, coeff.shape[1] - 1)[:, :, None].expand(batch, slots, length)
        row = torch.gather(coeff, 1, scale_index)
        return row.gather(2, time.clamp(0, length - 1).unsqueeze(-1)).squeeze(-1)
