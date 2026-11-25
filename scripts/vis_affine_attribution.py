"""Affine maps and token attribution for the beginning 1-peak vs 2-peak captions."""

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
BEG_FRAMES = 11
KEEP_LOW = 2


def load_model(device: torch.device) -> STFTSpaceDenoiser:
    checkpoint = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = checkpoint.get("config") or {}
    model = STFTSpaceDenoiser(
        str(QWEN),
        length=128,
        n_fft=int(cfg.get("n_fft", 32)),
        hop=int(cfg.get("hop", 4)),
        d_model=int(cfg.get("d_model", 64)),
        n_layers=int(cfg.get("n_layers", 3)),
        n_heads=int(cfg.get("n_heads", 8)),
        n_steps=int(cfg.get("n_steps", 50)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def tokens_of(model: STFTSpaceDenoiser, caption: str) -> list[str]:
    encoded = model.caption.tokenizer(caption, return_tensors="pt")
    return model.caption.tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].tolist())


@torch.no_grad()
def affine_and_attn(model: STFTSpaceDenoiser, caption: str, device: torch.device):
    caught: dict[str, torch.Tensor] = {}
    attn_mod = model.affine.cell_attn.layers[-1].multihead_attn
    orig = attn_mod.forward

    def wrapped(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = True
        out, weights = orig(*args, **kwargs)
        caught["w"] = weights.detach()
        return out, weights

    attn_mod.forward = wrapped
    try:
        text, pad = model.caption([caption])
        t = torch.tensor([T_STEP], device=device)
        scale, shift_r, shift_i = model.affine(text, pad, t)
    finally:
        attn_mod.forward = orig
    attn = caught["w"][0].cpu().numpy()
    n_freq, n_frame = model.cfg.n_freq, model.cfg.n_frame
    attn = attn.reshape(n_freq, n_frame, -1)
    return {
        "alpha": scale[0].cpu().numpy(),
        "beta_r": shift_r[0].cpu().numpy(),
        "beta_i": shift_i[0].cpu().numpy(),
        "attn": attn,
        "tokens": tokens_of(model, caption),
    }


def region_stats(alpha, beta_r, beta_i):
    mag = np.sqrt(beta_r**2 + beta_i**2)
    beg = np.s_[KEEP_LOW:, :BEG_FRAMES]
    rest_mask = np.ones(alpha.shape, dtype=bool)
    rest_mask[KEEP_LOW:, :BEG_FRAMES] = False
    return {
        "beg_alpha": float(alpha[beg].mean()),
        "beg_beta": float(mag[beg].mean()),
        "rest_alpha": float(alpha[rest_mask].mean()),
        "rest_beta": float(mag[rest_mask].mean()),
    }


def top_tokens(attn, tokens, frame_slice):
    mass = attn[:, frame_slice, :].mean(axis=(0, 1))
    order = np.argsort(-mass)
    rows = []
    for idx in order[:8]:
        if idx >= len(tokens):
            continue
        rows.append({"token": tokens[idx], "mass": float(mass[idx])})
    return rows


def heatmap(ax, grid, title, vmin, vmax, cmap):
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.add_patch(
        plt.Rectangle((-0.5, KEEP_LOW - 0.5), BEG_FRAMES, grid.shape[0] - KEEP_LOW, fill=False, lw=1.2, color="white")
    )
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("frame τ")
    ax.set_ylabel("freq f")
    ax.axvline(BEG_FRAMES - 0.5, color="white", ls="--", lw=0.8)
    return im


def main() -> None:
    device = torch.device("cpu")
    print("loading checkpoint on CPU", flush=True)
    model = load_model(device)
    names = [("single_beg", BEFORE), ("double_beg", DONOR), ("ablate_double_to_single", ABLATED)]
    packed = {}
    for name, caption in names:
        print(f"affine {name}", flush=True)
        packed[name] = affine_and_attn(model, caption, device)
        packed[name]["caption"] = caption
        packed[name]["stats"] = region_stats(
            packed[name]["alpha"], packed[name]["beta_r"], packed[name]["beta_i"]
        )
        packed[name]["attn_beg"] = top_tokens(packed[name]["attn"], packed[name]["tokens"], slice(0, BEG_FRAMES))
        packed[name]["attn_end"] = top_tokens(packed[name]["attn"], packed[name]["tokens"], slice(-11, None))

    delta = packed["double_beg"]["alpha"] - packed["ablate_double_to_single"]["alpha"]
    delta_b = np.sqrt(packed["double_beg"]["beta_r"] ** 2 + packed["double_beg"]["beta_i"] ** 2) - np.sqrt(
        packed["ablate_double_to_single"]["beta_r"] ** 2 + packed["ablate_double_to_single"]["beta_i"] ** 2
    )

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4), constrained_layout=True)
    heatmap(axes[0, 0], packed["single_beg"]["alpha"], "α  |  single peak at beginning", 0.7, 1.3, "coolwarm")
    heatmap(
        axes[0, 1],
        np.sqrt(packed["single_beg"]["beta_r"] ** 2 + packed["single_beg"]["beta_i"] ** 2),
        "|β|  |  single peak at beginning",
        0.0,
        0.35,
        "magma",
    )
    heatmap(axes[0, 2], packed["double_beg"]["alpha"], "α  |  double peaks at beginning", 0.7, 1.3, "coolwarm")
    heatmap(
        axes[1, 0],
        np.sqrt(packed["double_beg"]["beta_r"] ** 2 + packed["double_beg"]["beta_i"] ** 2),
        "|β|  |  double peaks at beginning",
        0.0,
        0.35,
        "magma",
    )
    heatmap(axes[1, 1], delta, "Δα  |  double − ablate('double peaks'→'single peak')", -0.15, 0.15, "coolwarm")
    heatmap(axes[1, 2], delta_b, "Δ|β|  |  same ablation", -0.12, 0.12, "coolwarm")
    fig.suptitle("Cell affine from the 1-peak / 2-peak captions  (white box = beginning, f≥2)", fontsize=11)
    fig.savefig(OUT / "affine_beg_one_to_two.png", dpi=160)
    fig.savefig(OUT / "affine_beg_one_to_two.pdf")

    summary = {
        "t": T_STEP,
        "note": "Learned CellAffine on the vis captions; white box is beginning mid/high cells.",
        "ideal_vis_rewrite": "To copy donor beginning cells: α=0, β=donor STFT on f≥2, τ<11; else α=1, β=0.",
        "stats": {name: packed[name]["stats"] for name in packed},
        "attn_beg": {name: packed[name]["attn_beg"] for name in packed},
        "attn_end": {name: packed[name]["attn_end"] for name in packed},
        "captions": {name: packed[name]["caption"] for name in packed},
        "delta_beg_alpha": float(delta[KEEP_LOW:, :BEG_FRAMES].mean()),
        "delta_beg_beta": float(delta_b[KEEP_LOW:, :BEG_FRAMES].mean()),
        "delta_rest_alpha": float(delta[:, BEG_FRAMES:].mean()),
    }
    (OUT / "affine_beg_one_to_two.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {OUT / 'affine_beg_one_to_two.png'}", flush=True)


if __name__ == "__main__":
    main()
