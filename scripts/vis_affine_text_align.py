"""See whether time-band foci + gated affine line up with caption words.

Cases include Synth-U morphs and a weather-style free caption. No peak-only mask.
"""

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
DATA = Path(r"C:\Users\Chuya\Desktop\ts-sae-control\vendor\Verbalts_SAE\datasets\synth-u")
QWEN = Path(
    r"C:\Users\Chuya\.cache\huggingface\hub\models--Qwen--Qwen3-Embedding-0.6B"
    r"\snapshots\97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
)
T_STEP = 24
KEYWORDS = (
    "beginning",
    "middle",
    "end",
    "peak",
    "peaks",
    "sag",
    "season",
    "trend",
    "rain",
    "afternoon",
    "morning",
    "temperature",
)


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
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    print("missing", missing, "unexpected", unexpected, flush=True)
    model.eval()
    return model


def pick_cases() -> list[tuple[str, str]]:
    caps = np.load(DATA / "test_text_caps.npy", allow_pickle=True).reshape(-1)
    found = {"single_beg": None, "double_beg": None, "sag_beg": None, "no_morph": None}
    for cap in caps:
        text = str(cap).replace("\n", " ")
        low = text.lower()
        if found["single_beg"] is None and "single peak at beginning" in low:
            found["single_beg"] = text
        if found["double_beg"] is None and "beginning part has double peaks" in low:
            found["double_beg"] = text
        if found["sag_beg"] is None and ("sag at beginning" in low or "beginning" in low and "sag" in low):
            found["sag_beg"] = text
        has_morph = any(w in low for w in ("peak", "sag"))
        if found["no_morph"] is None and not has_morph and ("trend" in low or "season" in low):
            found["no_morph"] = text
        if all(found.values()):
            break
    cases = [(k, v) for k, v in found.items() if v]
    cases.append(
        (
            "weather_free",
            "Light rain in the morning, temperature falling in the afternoon, "
            "then a dry and stable evening with no local spikes.",
        )
    )
    return cases


def hook_cross_attn(module: torch.nn.Module, store: dict, key: str) -> None:
    attn_mod = module.layers[-1].multihead_attn
    orig = attn_mod.forward

    def wrapped(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = True
        out, weights = orig(*args, **kwargs)
        store[key] = weights.detach()
        return out, weights

    attn_mod.forward = wrapped
    store[f"_{key}_restore"] = (attn_mod, orig)


def unhook(store: dict, key: str) -> None:
    attn_mod, orig = store[f"_{key}_restore"]
    attn_mod.forward = orig


@torch.no_grad()
def run_case(model: STFTSpaceDenoiser, caption: str, device: torch.device) -> dict:
    store: dict = {}
    hook_cross_attn(model.affine.stage_attn, store, "stage")
    hook_cross_attn(model.affine.cell_attn, store, "cell")
    try:
        tokens, pad = model.caption([caption])
        t = torch.tensor([T_STEP], device=device)
        scale, shift_r, shift_i = model.affine(tokens, pad, t)
    finally:
        unhook(store, "stage")
        unhook(store, "cell")
    tok = model.caption.tokenizer.convert_ids_to_tokens(
        model.caption.tokenizer(caption, return_tensors="pt")["input_ids"][0].tolist()
    )
    stage_w = store["stage"][0].cpu().numpy()
    cell_w = store["cell"][0].cpu().numpy()
    n_freq, n_frame = model.cfg.n_freq, model.cfg.n_frame
    cell_w = cell_w.reshape(n_freq, n_frame, -1)
    entropy = -(cell_w * np.log(cell_w + 1e-8)).sum(-1)
    bands = model.affine.time_bands(device).cpu().numpy()
    keyword_hits = {}
    for word in KEYWORDS:
        idxs = [i for i, tkn in enumerate(tok) if word in tkn.lower().replace("Ġ", "").replace("▁", "")]
        if not idxs:
            continue
        keyword_hits[word] = {
            "stage": [float(stage_w[s, idxs].sum()) for s in range(stage_w.shape[0])],
            "cell_beg": float(cell_w[:, bands == 0, :][..., idxs].sum() / max((bands == 0).sum() * n_freq, 1)),
            "cell_mid": float(cell_w[:, bands == 1, :][..., idxs].sum() / max((bands == 1).sum() * n_freq, 1)),
            "cell_end": float(cell_w[:, bands == 2, :][..., idxs].sum() / max((bands == 2).sum() * n_freq, 1)),
        }
    return {
        "caption": caption,
        "tokens": tok,
        "alpha_mean": float(scale.mean()),
        "alpha_std": float(scale.std()),
        "beta_abs_mean": float(torch.sqrt(shift_r**2 + shift_i**2).mean()),
        "beta_abs_std": float(torch.sqrt(shift_r**2 + shift_i**2).std()),
        "gate_mean": float(torch.sigmoid(model.affine.gate_head.bias).item()) if False else None,
        "maps": {
            "alpha": scale[0].cpu().numpy(),
            "beta": torch.sqrt(shift_r[0] ** 2 + shift_i[0] ** 2).cpu().numpy(),
            "entropy": entropy,
        },
        "stage_attn": stage_w,
        "keyword_hits": keyword_hits,
        "entropy_mean": float(entropy.mean()),
        "uniform_entropy": float(np.log(len(tok))),
    }


def token_label(tok: str) -> str:
    return tok.replace("Ġ", "").replace("▁", "")


def main() -> None:
    device = torch.device("cpu")
    model = load_model(device)
    cases = pick_cases()
    reports = []
    n = len(cases)
    fig, axes = plt.subplots(n, 4, figsize=(14.5, 2.6 * n), constrained_layout=True)
    if n == 1:
        axes = np.array([axes])
    for row, (name, caption) in enumerate(cases):
        print("case", name, flush=True)
        out = run_case(model, caption, device)
        out["name"] = name
        reports.append({k: v for k, v in out.items() if k != "maps" and k != "stage_attn"})
        ax = axes[row]
        ax[0].imshow(out["maps"]["alpha"], origin="lower", aspect="auto", vmin=0.75, vmax=1.25, cmap="coolwarm")
        ax[0].set_title(f"{name}  α", fontsize=9)
        ax[1].imshow(out["maps"]["beta"], origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=0.25)
        ax[1].set_title("|β| gated", fontsize=9)
        ax[2].imshow(out["maps"]["entropy"], origin="lower", aspect="auto", cmap="viridis")
        ax[2].set_title(f"cell attn entropy (↓=sharper)  mean={out['entropy_mean']:.2f}/{out['uniform_entropy']:.2f}", fontsize=8)
        stage = out["stage_attn"]
        labels = [token_label(t) for t in out["tokens"]]
        im = ax[3].imshow(stage, aspect="auto", cmap="Blues", vmin=0)
        ax[3].set_yticks([0, 1, 2], ["early τ", "mid τ", "late τ"])
        step = max(1, len(labels) // 8)
        ax[3].set_xticks(range(0, len(labels), step), labels[::step], rotation=75, fontsize=7)
        ax[3].set_title("time-band foci → tokens", fontsize=9)
        for col in range(3):
            ax[col].axvline(10.5, color="white", ls="--", lw=0.7)
            ax[col].set_xlabel("frame")
            ax[col].set_ylabel("freq")
        print(name, "α", out["alpha_mean"], "±", out["alpha_std"], "H", out["entropy_mean"], flush=True)

    fig.suptitle("Text alignment after time-band routing (no peak-only mask)", fontsize=12)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "affine_text_align_cases.png", dpi=150)
    fig.savefig(OUT / "affine_text_align_cases.pdf")
    slim = []
    for item in reports:
        slim.append(
            {
                "name": item["name"],
                "caption": item["caption"],
                "alpha_mean": item["alpha_mean"],
                "alpha_std": item["alpha_std"],
                "beta_abs_mean": item["beta_abs_mean"],
                "beta_abs_std": item["beta_abs_std"],
                "entropy_mean": item["entropy_mean"],
                "uniform_entropy": item["uniform_entropy"],
                "keyword_hits": item["keyword_hits"],
                "tokens": item["tokens"],
            }
        )
    (OUT / "affine_text_align_cases.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")
    print(json.dumps(slim, indent=2)[:4000], flush=True)
    print("wrote", OUT / "affine_text_align_cases.png", flush=True)


if __name__ == "__main__":
    main()
