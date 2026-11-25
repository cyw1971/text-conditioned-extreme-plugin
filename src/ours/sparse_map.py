"""Text affines the wavelet of the current noisy series and gates cross-attention.

Qwen3-Embedding-0.6B stays frozen and returns one state per token. Each wavelet
scale has one multiply and one shift. Four patch branches use four layers, gated
cross-attention, a time mark on every sample, and a skip sum divided by sqrt(4).
Denoising is the only loss.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from ours.text import EventTokenizer, sinusoidal_time
from step1.cwt import cwt_coeff


class SynthVocabEncoder(nn.Module):
    """Closed synth-0 word vectors, contextualized in caption order."""

    def __init__(self, vocab: dict[str, int], d_model: int, n_heads: int, n_layers: int = 2, max_len: int = 128):
        super().__init__()
        self.vocab = vocab
        self.max_len = max_len
        self.embed = nn.Embedding(max(vocab.values()) + 1, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        self.norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, norm=nn.LayerNorm(d_model))

    def ids_of(self, captions: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        rows = []
        for caption in captions:
            ids = [self.vocab[token] for token in caption.lower().replace(".", " ").split() if token in self.vocab]
            rows.append(ids)
        width = max(len(row) for row in rows)
        if width > self.max_len:
            raise ValueError(f"caption length {width} exceeds {self.max_len}")
        tokens = torch.zeros(len(rows), width, dtype=torch.long, device=device)
        pad = torch.ones(len(rows), width, dtype=torch.bool, device=device)
        for index, row in enumerate(rows):
            tokens[index, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
            pad[index, : len(row)] = False
        return tokens, pad

    def forward(self, captions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, pad = self.ids_of(captions, self.embed.weight.device)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.norm(self.embed(tokens) + self.pos(positions)[None, :, :])
        causal = torch.triu(torch.ones(tokens.shape[1], tokens.shape[1], device=tokens.device, dtype=torch.bool), diagonal=1)
        return self.encoder(hidden, mask=causal, src_key_padding_mask=pad), pad


class QwenTokenEncoder(nn.Module):
    """Frozen Qwen token states, projected to the denoiser width. No sentence pool."""

    def __init__(self, model_path: str, d_model: int, max_len: int = 256):
        super().__init__()
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16)
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        hidden = self.model.config.hidden_size
        self.proj = nn.Sequential(
            nn.Linear(hidden, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, d_model),
        )

    def forward(self, captions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.proj[0].weight.device)
        attention = encoded["attention_mask"].to(input_ids.device)
        with torch.no_grad():
            hidden = self.model(input_ids=input_ids, attention_mask=attention).last_hidden_state
        return self.proj(hidden.float()), attention == 0


class TextAffine(nn.Module):
    """One multiply and one shift per wavelet scale. Heads start at identity."""

    def __init__(self, d_model: int, n_scale: int, n_branch: int, n_layers: int, n_steps: int, n_heads: int, length: int):
        super().__init__()
        del length
        self.n_scale = n_scale
        self.n_branch = n_branch
        self.n_layers = n_layers
        self.n_stages = 3
        self.seg = n_steps // self.n_stages + 1
        self.scale_emb = nn.Parameter(torch.randn(1, n_scale, d_model) * 0.02)
        self.stage_query = nn.Parameter(torch.randn(1, self.n_stages, d_model) * 0.02)
        self.gate_query = nn.Parameter(torch.randn(1, n_branch * n_layers, d_model) * 0.02)
        self.scale_attn = self._decoder(d_model, n_heads)
        self.stage_attn = self._decoder(d_model, n_heads)
        self.gate_attn = self._decoder(d_model, n_heads)
        self.scale_head = nn.Linear(d_model, 2)
        self.gate_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    @staticmethod
    def _decoder(d_model: int, n_heads: int) -> nn.TransformerDecoder:
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        return nn.TransformerDecoder(layer, num_layers=2)

    def forward(self, tokens: torch.Tensor, pad: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = tokens.shape[0]
        stage_h = self.stage_attn(self.stage_query.expand(batch, -1, -1), tokens, memory_key_padding_mask=pad)
        index = (t // self.seg).clamp(max=self.n_stages - 1)
        stage = stage_h[torch.arange(batch, device=tokens.device), index]
        scale_h = self.scale_attn(self.scale_emb.expand(batch, -1, -1) + stage[:, None, :], tokens, memory_key_padding_mask=pad)
        raw = self.scale_head(scale_h)
        scale = 1.0 + torch.tanh(raw[..., 0])
        shift = 0.5 * torch.tanh(raw[..., 1])
        gate_h = self.gate_attn(self.gate_query.expand(batch, -1, -1), tokens, memory_key_padding_mask=pad)
        gate = torch.sigmoid(self.gate_head(gate_h + stage[:, None, :]).squeeze(-1))
        return scale, shift, gate.view(batch, self.n_branch, self.n_layers)


def apply_affine(canvas: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    return scale[:, :, None] * canvas + shift[:, :, None]


class BranchLayer(nn.Module):
    """Self-attention over time points, then cross-attention to this branch's wavelet tokens."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)
        self.cross = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.split = nn.Linear(d_model, d_model * 2)

    def forward(
        self, hidden: torch.Tensor, tokens: torch.Tensor, pad: torch.Tensor, gate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        incoming = hidden
        query = self.norm_self(hidden)
        mixed, _ = self.self_attn(query, query, query, need_weights=False)
        hidden = hidden + mixed
        query = self.norm_cross(hidden)
        mixed, _ = self.cross(query, tokens, tokens, key_padding_mask=pad, need_weights=False)
        hidden = hidden + gate[:, None, None] * mixed
        hidden = hidden + self.ff(self.norm_ff(hidden))
        residual, skip = self.split(hidden).chunk(2, dim=-1)
        return (incoming + residual) / math.sqrt(2.0), skip


class ScaleBranch(nn.Module):
    """One additive piece. Each sample keeps its time, then samples are grouped into patches."""

    def __init__(self, length: int, patch: int, d_model: int, n_heads: int, n_steps: int, n_layers: int):
        super().__init__()
        if length % patch != 0:
            raise ValueError(f"length {length} is not divisible by patch {patch}")
        self.patch = patch
        self.point = nn.Linear(1, d_model)
        self.patch_proj = nn.Linear(patch * d_model, d_model)
        self.diff = nn.Embedding(n_steps, d_model)
        self.layers = nn.ModuleList(BranchLayer(d_model, n_heads) for _ in range(n_layers))
        self.out = nn.Linear(d_model, patch)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        gates: torch.Tensor,
    ) -> torch.Tensor:
        tokens, _time, valid = pack
        batch, length = x_t.shape
        positions = torch.arange(length, device=x_t.device)
        point = self.point(x_t.unsqueeze(-1)) + sinusoidal_time(positions, self.point.out_features)[None, :, :]
        patches = point.reshape(batch, length // self.patch, self.patch, -1)
        hidden = self.patch_proj(patches.flatten(-2)) + self.diff(t)[:, None, :]
        pad = ~valid
        pad = pad.clone()
        pad[~valid.any(dim=1)] = False
        skips = []
        for layer, gate in zip(self.layers, gates.unbind(dim=1)):
            hidden, skip = layer(hidden, tokens, pad, gate)
            skips.append(skip)
        mixed = torch.stack(skips).sum(dim=0) / math.sqrt(len(self.layers))
        return self.out(mixed).reshape(batch, length)


# Wavelet rows and patch length for each branch.
BRANCHES = (
    ("trend", (9, 10, 11), 32),
    ("period", (7, 8, 9, 10, 11), 16),
    ("hf", (2, 3, 4), 4),
    ("residual", (0, 1, 4, 5, 8), 8),
)


class SparseMapGenerator(nn.Module):
    def __init__(
        self,
        qwen_path: str,
        n_scale: int,
        n_events: int,
        length: int,
        d_model: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        n_steps: int = 50,
        n_keep: int = 1024,
    ):
        super().__init__()
        del n_events, n_keep
        self.n_scale = n_scale
        self.length = length
        self.caption = QwenTokenEncoder(qwen_path, d_model)
        self.affine = TextAffine(d_model, n_scale, len(BRANCHES), n_layers, n_steps, n_heads, length)
        self.tokens = EventTokenizer(n_scale, length, d_model, n_events=1)
        self.branches = nn.ModuleDict(
            {name: ScaleBranch(length, patch, d_model, n_heads, n_steps, n_layers) for name, _scales, patch in BRANCHES}
        )

    def row_tokens(self, canvas: torch.Tensor, scales: tuple[int, ...]):
        """Keep cells with energy and order them by time, then scale."""
        chosen = canvas[:, scales, :]
        batch, n_row, length = chosen.shape
        value = chosen.permute(0, 2, 1).reshape(batch, length * n_row)
        time = torch.arange(length, device=canvas.device).repeat_interleave(n_row)
        time = time.unsqueeze(0).expand(batch, -1)
        scale = torch.tensor(scales, device=canvas.device).repeat(length)
        scale = scale.unsqueeze(0).expand(batch, -1)
        valid = value.abs() > 1e-3
        width = torch.zeros_like(value)
        tokens = self.tokens.encode(time, scale, value, width, valid)
        return tokens, time, valid

    def packs_from_wavelet(self, canvas: torch.Tensor) -> dict:
        return {name: self.row_tokens(canvas, scales) for name, scales, _patch in BRANCHES}

    def train(self, mode: bool = True):
        super().train(mode)
        self.caption.model.eval()
        return self

    def wavelet_of(
        self, x_t: torch.Tensor, captions: list[str], filters: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, pad = self.caption(captions)
        scale, shift, gates = self.affine(tokens, pad, t)
        return apply_affine(cwt_coeff(x_t, filters), scale, shift), gates

    def denoise(self, x_t, t, packs: dict, gates: torch.Tensor) -> torch.Tensor:
        total = x_t.new_zeros(x_t.shape)
        for index, (name, _scales, _patch) in enumerate(BRANCHES):
            total = total + self.branches[name](x_t, t, packs[name], gates[:, index])
        return total

    def losses(self, x0, x_t, t, captions: list[str], filters) -> tuple[torch.Tensor, dict[str, float]]:
        canvas, gates = self.wavelet_of(x_t, captions, filters, t)
        pred = self.denoise(x_t, t, self.packs_from_wavelet(canvas), gates)
        loss = F.mse_loss(pred, x0)
        return loss, {"denoise": float(loss.detach())}
