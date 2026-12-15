"""Generate Introduction Figure 1 & quantitative evidence:
'Global continuous conditioning averages out local sharp spikes' across
both Diffusion (VerbalTS-Qwen3) and Flow Matching (T2S) on Synth-EX test_extreme.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plugin.stft_utils import stft_1d  # noqa: E402
from synthex.generator import THETA_EXT, TOPO_DOUBLE  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
OUT = ROOT / "outputs" / "intro_evidence"


def compute_stats(arr: np.ndarray, b_gt: np.ndarray) -> dict:
    # Residual prominence & max slope
    res = arr - b_gt
    max_res = np.abs(res).max(axis=1)
    max_slope = np.abs(np.diff(arr, axis=1)).max(axis=1)
    # STFT high-freq (f >= 2) energy ratio
    with torch.no_grad():
        S = stft_1d(torch.from_numpy(arr.astype(np.float32)))
        e_all = (S.abs() ** 2).sum(dim=(1, 2)).numpy() + 1e-8
        e_hf = (S[:, 2:, :].abs() ** 2).sum(dim=(1, 2)).numpy()
        hf_ratio = e_hf / e_all
    return {
        "mean_max_res": float(np.mean(max_res)),
        "frac_res_gt_theta_ext": float(np.mean(max_res >= THETA_EXT)),
        "mean_max_slope": float(np.mean(max_slope)),
        "mean_hf_energy_ratio": float(np.mean(hf_ratio)),
        "hf_ratio_arr": hf_ratio,
        "max_slope_arr": max_slope,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gt = np.load(DATA / "test_extreme_ts.npy")[:, :, 0].astype(np.float32)
    meta = dict(np.load(DATA / "test_extreme_meta_gt.npz"))
    b_gt = meta["b_gt"].astype(np.float32)
    caps = [str(c) for c in np.load(DATA / "test_extreme_text_caps.npy", allow_pickle=True)]

    arms = {
        "GT (Synth-EX)": gt,
        "VerbalTS (V0)": np.load(ROOT / "outputs/verbalts_qwen_host/gen_test_extreme.npy"),
        "T2S (V0)": np.load(ROOT / "outputs/t2s_qwen_host/gen_test_extreme.npy"),
        "VerbalTS + SpecEX": np.load(ROOT / "outputs/synthex_unified_both/verbalts/gen_test_extreme_diff_lock_4_1.npy"),
        "T2S + SpecEX": np.load(ROOT / "outputs/synthex_unified_both/t2s/gen_test_extreme_diff_lock_4_1.npy"),
    }

    stats_all = {k: compute_stats(v, b_gt) for k, v in arms.items()}
    gt_slope = stats_all["GT (Synth-EX)"]["mean_max_slope"]
    gt_hf = stats_all["GT (Synth-EX)"]["mean_hf_energy_ratio"]

    summary = {}
    for k, s in stats_all.items():
        summary[k] = {
            "mean_max_res": s["mean_max_res"],
            "frac_res_gt_theta_ext": s["frac_res_gt_theta_ext"],
            "mean_max_slope": s["mean_max_slope"],
            "slope_ratio_vs_gt": s["mean_max_slope"] / gt_slope,
            "mean_hf_energy_ratio": s["mean_hf_energy_ratio"],
            "hf_ratio_vs_gt": s["mean_hf_energy_ratio"] / gt_hf,
        }
    (OUT / "intro_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Pick 1 clean, high-correlation rescue case per topology (4 curve panels total)
    from synthex.generator import TOPO_SHARP, TOPO_SKEWED, TOPO_SLOW_FALL  # noqa: E402
    gt_res_max = np.abs(gt - b_gt).max(axis=1)
    v_res_max = np.abs(arms["VerbalTS (V0)"] - b_gt).max(axis=1)
    t_res_max = np.abs(arms["T2S (V0)"] - b_gt).max(axis=1)
    p_arr = arms["VerbalTS + SpecEX"]
    p_res_max = np.abs(p_arr - b_gt).max(axis=1)
    corrs_p = np.array([float(np.corrcoef(gt[i], p_arr[i])[0, 1]) for i in range(len(gt))])
    peak_err = np.abs(p_res_max - gt_res_max)
    gap = (gt_res_max - np.maximum(v_res_max, t_res_max)) + 1.8 * corrs_p - 0.9 * peak_err

    topo_specs = [
        (TOPO_SHARP, "(a) Sharp Impulse Smoothing"),
        (TOPO_SKEWED, "(b) Skewed Surge (Fast-Rise Slow-Decay)"),
        (TOPO_DOUBLE, "(c) Double-Peak Merging & Attenuation"),
        (TOPO_SLOW_FALL, "(d) Slow-Fall Drop (Slow-Rise Fast-Fall)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0))
    fig.patch.set_facecolor("white")
    t = np.arange(128)
    cols = {
        "GT (Synth-EX)": "#111827",
        "VerbalTS (V0)": "#2563eb",
        "T2S (V0)": "#7c3aed",
        "VerbalTS + SpecEX": "#dc2626",
    }

    used: set[int] = set()
    for ax, (topo_id, title) in zip(axes.flat, topo_specs):
        has_t = (meta["ev_topology"] == topo_id).any(axis=1)
        # Prefer extreme event of this exact topology
        has_t_ext = ((meta["ev_topology"] == topo_id) & (meta["ev_regime"] == 2) & meta["ev_valid"]).any(axis=1)
        mask = has_t_ext if has_t_ext.any() else has_t
        good = mask & (corrs_p > 0.72) & (peak_err < 1.1) & (gt_res_max > np.maximum(v_res_max, t_res_max) + 0.45)
        for u in used:
            good[u] = False
        if not good.any():
            good = mask.copy()
            for u in used:
                good[u] = False
        idx = int(np.argmax(np.where(good, gap, -1e9)))
        used.add(idx)

        for name in ("GT (Synth-EX)", "VerbalTS (V0)", "T2S (V0)", "VerbalTS + SpecEX"):
            ls = "-" if name in ("GT (Synth-EX)", "VerbalTS + SpecEX") else "--"
            lw = 2.1 if name == "GT (Synth-EX)" else (1.8 if "SpecEX" in name else 1.35)
            ax.plot(t, arms[name][idx], color=cols[name], ls=ls, lw=lw, label=name, alpha=0.92)
        ax.set_title(f"{title} (Case #{idx})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Time Step", fontsize=9)
        ax.set_ylabel("Value", fontsize=9)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax is axes[0, 0]:
            ax.legend(fontsize=8.2, loc="best", frameon=True, framealpha=0.9)

    fig.suptitle("Why Global Continuous Conditioning Smooths Out Local Extremes (Synth-EX test_extreme)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT / "fig1_spike_smoothing.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
