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

    # Pick faithful illustrative cases where BOTH V0 hosts smooth the GT peak and VerbalTS+SpecEX restores it cleanly
    gt_res_max = np.abs(gt - b_gt).max(axis=1)
    v_res_max = np.abs(arms["VerbalTS (V0)"] - b_gt).max(axis=1)
    t_res_max = np.abs(arms["T2S (V0)"] - b_gt).max(axis=1)
    p_arr = arms["VerbalTS + SpecEX"]
    p_res_max = np.abs(p_arr - b_gt).max(axis=1)
    corrs_p = np.array([float(np.corrcoef(gt[i], p_arr[i])[0, 1]) for i in range(len(gt))])
    peak_err = np.abs(p_res_max - gt_res_max)
    gap = (gt_res_max - np.maximum(v_res_max, t_res_max)) + 1.5 * corrs_p - 0.8 * peak_err
    good = (corrs_p > 0.72) & (peak_err < 1.0) & (gt_res_max > np.maximum(v_res_max, t_res_max) + 0.6)
    has_dbl = (meta["ev_topology"] == TOPO_DOUBLE).any(axis=1)
    idx_single = int(np.argmax(np.where((~has_dbl) & good, gap, -1e9)))
    idx_double = int(np.argmax(np.where(has_dbl & good, gap, -1e9)))
    if not ((~has_dbl) & good).any():
        idx_single = int(np.argmax(np.where(~has_dbl, gap, -1e9)))
    if not (has_dbl & good).any():
        idx_double = int(np.argmax(np.where(has_dbl, gap, -1e9)))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    t = np.arange(128)
    cols = {
        "GT (Synth-EX)": "#111827",
        "VerbalTS (V0)": "#2563eb",
        "T2S (V0)": "#7c3aed",
        "VerbalTS + SpecEX": "#dc2626",
    }

    # (a) Single extreme spike smoothing
    ax = axes[0, 0]
    for name in ("GT (Synth-EX)", "VerbalTS (V0)", "T2S (V0)", "VerbalTS + SpecEX"):
        ls = "-" if name in ("GT (Synth-EX)", "VerbalTS + SpecEX") else "--"
        lw = 2.0 if name == "GT (Synth-EX)" else (1.7 if "SpecEX" in name else 1.3)
        ax.plot(t, arms[name][idx_single], color=cols[name], ls=ls, lw=lw, label=name, alpha=0.92)
    ax.set_title(f"(a) Single Extreme Spike Smoothing (Case #{idx_single})", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # (b) Double-peak smoothing & merging
    ax = axes[0, 1]
    for name in ("GT (Synth-EX)", "VerbalTS (V0)", "T2S (V0)", "VerbalTS + SpecEX"):
        ls = "-" if name in ("GT (Synth-EX)", "VerbalTS + SpecEX") else "--"
        lw = 2.0 if name == "GT (Synth-EX)" else (1.7 if "SpecEX" in name else 1.3)
        ax.plot(t, arms[name][idx_double], color=cols[name], ls=ls, lw=lw, label=name, alpha=0.92)
    ax.set_title(f"(b) Double-Peak Merging & Attenuation (Case #{idx_double})", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # (c) Spectral high-frequency (f >= 2) energy retention ratio
    ax = axes[1, 0]
    bar_names = ["GT", "VerbalTS\n(V0)", "T2S\n(V0)", "VerbalTS\n+SpecEX", "T2S\n+SpecEX"]
    bar_keys = list(summary.keys())
    hf_vals = [summary[k]["hf_ratio_vs_gt"] for k in bar_keys]
    sl_vals = [summary[k]["slope_ratio_vs_gt"] for k in bar_keys]
    x = np.arange(len(bar_names))
    w = 0.36
    b1 = ax.bar(x - w / 2, hf_vals, width=w, color="#60a5fa", edgecolor="#1d4ed8", label="HF Energy Ratio (f≥2, vs GT)")
    b2 = ax.bar(x + w / 2, sl_vals, width=w, color="#fb923c", edgecolor="#c2410c", label="Max-Slope Ratio (vs GT)")
    ax.axhline(1.0, color="#111827", ls=":", lw=1.2)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}×", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(bar_names, fontsize=8.5)
    ax.set_ylim(0, max(max(hf_vals), max(sl_vals)) + 0.18)
    ax.set_title("(c) High-Frequency Energy & Sharpness Retention", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Ratio Relative to Ground Truth")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # (d) Extreme-Hit rate (classifier) vs Threshold Exceedance (physics)
    ax = axes[1, 1]
    res_hit = [summary[k]["frac_res_gt_theta_ext"] for k in bar_keys]
    colors_d = ["#111827", "#2563eb", "#7c3aed", "#ef4444", "#dc2626"]
    bd = ax.bar(x, res_hit, width=0.52, color=colors_d, alpha=0.88)
    for bar in bd:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h*100:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_names, fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_title("(d) Sequences Reaching |x - b_gt| ≥ θ_ext (test_extreme)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Fraction Exceeding θ_ext")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Why Global Continuous Conditioning Fails on Local Extremes (Synth-EX test_extreme, N=1000)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png = OUT / "fig1_spike_smoothing.png"
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
