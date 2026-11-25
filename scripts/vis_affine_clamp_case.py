"""Same 1-peak / 2-peak captions: tanh vs clip(min, max) on affine heads."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ours.stft_space import STFTSpaceDenoiser

CKPT = ROOT / "outputs" / "synthu_c" / "best.pt"
OUT = ROOT / "outputs" / "proposal_figs"
QWEN = Path(
    r"C:\Users\Chuya\.cache\huggingface\hub\models--Qwen--Qwen3-Embedding-0.6B"
    r"\snapshots\97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
)
BEFORE = (
    "The time series has a high frequency signal of 16 frequencies. "
    "A single peak at beginning area.There are double peaks at end. "
    "There is 1 season cycle. The time series has a exp and down trend."
)
DONOR = (
    "The beginning part has double peaks. There is 0 season cycle. "
    "The trend type is exp.The trend direction is down. "
    "The time series has a high frequency signal of 16 frequencies."
)
ABLATED = DONOR.replace("double peaks", "single peak")
T_STEP = 24
BEG = np.s_[2:, :11]


def load_model(device: torch.device) -> STFTSpaceDenoiser:
    checkpoint = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = checkpoint.get("config") or {}
    model = STFTSpaceDenoiser(
        str(QWEN),
        128,
        int(cfg.get("n_fft", 32)),
        int(cfg.get("hop", 4)),
        int(cfg.get("d_model", 64)),
        int(cfg.get("n_layers", 3)),
        int(cfg.get("n_heads", 8)),
        int(cfg.get("n_steps", 50)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


@torch.no_grad()
def raw_maps(model: STFTSpaceDenoiser, caption: str, device: torch.device) -> np.ndarray:
    affine = model.affine
    tokens, pad = model.caption([caption])
    t = torch.tensor([T_STEP], device=device)
    batch = tokens.shape[0]
    stage_h = affine.stage_attn(affine.stage_query.expand(batch, -1, -1), tokens, memory_key_padding_mask=pad)
    index = (t // affine.seg).clamp(max=affine.n_stages - 1)
    stage = stage_h[torch.arange(batch, device=tokens.device), index]
    query = affine.freq_emb[None, :, None, :] + affine.frame_emb[None, None, :, :] + stage[:, None, None, :]
    query = query.reshape(batch, affine.n_freq * affine.n_frame, -1)
    cell_h = affine.cell_attn(query, tokens, memory_key_padding_mask=pad)
    raw = affine.cell_head(cell_h).view(batch, affine.n_freq, affine.n_frame, 3)
    raw = raw.clone()
    raw[:, 0, :, 2] = 0.0
    raw[:, -1, :, 2] = 0.0
    return raw[0].cpu().numpy()


def apply_tanh(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    alpha = 1.0 + np.tanh(raw[..., 0])
    beta = np.sqrt((0.5 * np.tanh(raw[..., 1])) ** 2 + (0.5 * np.tanh(raw[..., 2])) ** 2)
    return alpha, beta


def apply_clip(raw: np.ndarray, a_min: float, a_max: float, b_abs: float) -> tuple[np.ndarray, np.ndarray]:
    alpha = np.clip(1.0 + raw[..., 0], a_min, a_max)
    br = np.clip(raw[..., 1], -b_abs, b_abs)
    bi = np.clip(raw[..., 2], -b_abs, b_abs)
    beta = np.sqrt(br**2 + bi**2)
    return alpha, beta


def stats(grid: np.ndarray) -> dict[str, float]:
    return {
        "min": float(grid.min()),
        "max": float(grid.max()),
        "mean": float(grid.mean()),
        "beg_mean": float(grid[BEG].mean()),
        "sat_hi": float(np.mean(grid >= 0.99 * grid.max())) if grid.size else 0.0,
    }


def heatmap(ax, grid, title, vmin, vmax, cmap):
    ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("frame")
    ax.set_ylabel("freq")
    ax.axvline(10.5, color="white", ls="--", lw=0.8)


def main() -> None:
    device = torch.device("cpu")
    print("load model", flush=True)
    model = load_model(device)
    raws = {name: raw_maps(model, cap, device) for name, cap in [
        ("single", BEFORE),
        ("double", DONOR),
        ("ablate", ABLATED),
    ]}
    d_raw = raws["double"] - raws["ablate"]
    tanh_a, tanh_b = apply_tanh(raws["double"])
    tanh_a0, tanh_b0 = apply_tanh(raws["ablate"])
    clip_a, clip_b = apply_clip(raws["double"], 0.0, 2.0, 0.5)
    clip_a0, clip_b0 = apply_clip(raws["ablate"], 0.0, 2.0, 0.5)
    clip2_a, clip2_b = apply_clip(raws["double"], 0.5, 1.5, 0.2)
    clip2_a0, clip2_b0 = apply_clip(raws["ablate"], 0.5, 1.5, 0.2)

    summary = {
        "raw": {k: {ch: stats(raws[k][..., i]) for i, ch in enumerate(("a", "br", "bi"))} for k in raws},
        "delta_raw_beg": {
            "a": float(d_raw[..., 0][BEG].mean()),
            "br": float(d_raw[..., 1][BEG].mean()),
            "bi": float(d_raw[..., 2][BEG].mean()),
            "abs_a": float(np.abs(d_raw[..., 0][BEG]).mean()),
        },
        "after": {
            "tanh_dalpha_beg": float((tanh_a - tanh_a0)[BEG].mean()),
            "tanh_dbeta_beg": float((tanh_b - tanh_b0)[BEG].mean()),
            "clip_0_2_dalpha_beg": float((clip_a - clip_a0)[BEG].mean()),
            "clip_0_2_dbeta_beg": float((clip_b - clip_b0)[BEG].mean()),
            "clip_tight_dalpha_beg": float((clip2_a - clip2_a0)[BEG].mean()),
            "clip_tight_dbeta_beg": float((clip2_b - clip2_b0)[BEG].mean()),
        },
        "note": "clip is torch.clamp-style on 1+raw / raw, not CLIP the model.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "affine_clamp_case.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    raw_a = raws["double"][..., 0]
    v = float(np.percentile(np.abs(raw_a), 99)) + 1e-6
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.6), constrained_layout=True)
    heatmap(axes[0, 0], raw_a, "raw for α  |  double-peak caption", -v, v, "coolwarm")
    heatmap(axes[0, 1], tanh_a, "α = 1+tanh(raw)  ∈ (0,2)", 0.7, 1.3, "coolwarm")
    heatmap(axes[0, 2], clip_a, "α = clip(1+raw, 0, 2)", 0.0, 2.0, "coolwarm")
    heatmap(axes[1, 0], d_raw[..., 0], "Δraw  |  double − ablate phrase", -v, v, "coolwarm")
    heatmap(axes[1, 1], clip_a - clip_a0, "Δα after clip(0,2)", -0.2, 0.2, "coolwarm")
    heatmap(axes[1, 2], clip2_a - clip2_a0, "Δα after clip(0.5,1.5)", -0.2, 0.2, "coolwarm")
    fig.suptitle("Same captions: tanh vs clip(min,max)  (dashed = beginning)", fontsize=11)
    fig.savefig(OUT / "affine_clamp_case.png", dpi=160)
    fig.savefig(OUT / "affine_clamp_case.pdf")
    print(f"wrote {OUT / 'affine_clamp_case.png'}", flush=True)


if __name__ == "__main__":
    main()
