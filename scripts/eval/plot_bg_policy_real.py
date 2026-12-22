"""Plot compact 2-panel comparison of Shadow-Locked vs. Host-Co-Adapted inference BG policy
across all 4 real-world benchmarks (3-seed mean +/- std deltas over Frozen Host).
Saves to docs/assets/fig_bg_policy_real.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
REF_JSON = ROOT / "outputs" / "real_3seed_results.json"
WO_JSON = ROOT / "outputs" / "real_wo_freeze_3seed.json"
OUT_PDF = ROOT / "docs" / "assets" / "fig_bg_policy_real.pdf"


def main() -> None:
    ref = json.loads(REF_JSON.read_text(encoding="utf-8"))
    wo = json.loads(WO_JSON.read_text(encoding="utf-8"))

    datasets = ["Traffic", "HH-Power", "Precipitation", "Grid-Freq"]
    labels = ["Traffic\n(Coupled)", "HH-Power\n(Mixed)", "Precip.\n(Decoupled)", "Grid-Freq\n(Decoupled)"]

    d_cttp_lock, s_cttp_lock = [], []
    d_cttp_coad, s_cttp_coad = [], []
    d_j_lock, s_j_lock = [], []
    d_j_coad, s_j_coad = [], []

    for d in datasets:
        h_seeds = ref[d]["VerbalTS"]["host_per_seed"]
        f_seeds = ref[d]["VerbalTS"]["specex_per_seed"]
        c_seeds = wo[d]["per_seed"]

        cttp_l = np.array([f["CTTP"] - h["CTTP"] for f, h in zip(f_seeds, h_seeds)])
        cttp_c = np.array([c["CTTP"] - h["CTTP"] for c, h in zip(c_seeds, h_seeds)])
        j_l = np.array([f["J-FTSD"] - h["J-FTSD"] for f, h in zip(f_seeds, h_seeds)])
        j_c = np.array([c["J-FTSD"] - h["J-FTSD"] for c, h in zip(c_seeds, h_seeds)])

        d_cttp_lock.append(cttp_l.mean()); s_cttp_lock.append(cttp_l.std(ddof=0))
        d_cttp_coad.append(cttp_c.mean()); s_cttp_coad.append(cttp_c.std(ddof=0))
        d_j_lock.append(j_l.mean()); s_j_lock.append(j_l.std(ddof=0))
        d_j_coad.append(j_c.mean()); s_j_coad.append(j_c.std(ddof=0))

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), constrained_layout=True)
    x = np.arange(len(datasets))
    w = 0.34
    c_lock = "#2B5B84"
    c_coad = "#D96B43"

    # Panel (a): Delta CTTP (higher is better)
    b1 = ax1.bar(x - w / 2, d_cttp_lock, w, yerr=s_cttp_lock, capsize=2.5, color=c_lock, edgecolor="white", linewidth=0.5, label=r"Shadow-Locked ($x_{\mathrm{bg}}=\hat{x}_{0,\mathrm{shadow}}$)")
    b2 = ax1.bar(x + w / 2, d_cttp_coad, w, yerr=s_cttp_coad, capsize=2.5, color=c_coad, edgecolor="white", linewidth=0.5, label=r"Host-Co-Adapted ($x_{\mathrm{bg}}=\hat{x}_0$)")
    ax1.axhline(0.0, color="#555555", linestyle="--", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel(r"$\Delta$CTTP vs. Host ($\uparrow$)")
    ax1.set_title("(a) Semantic Alignment Gain Over Frozen Host")
    ax1.set_ylim(-0.5, 16.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    for rect, val in zip(b1, d_cttp_lock):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.55, f"+{val:.1f}", ha="center", va="bottom", fontsize=6.8, color=c_lock, fontweight="bold")
    for rect, val in zip(b2, d_cttp_coad):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.55, f"+{val:.1f}", ha="center", va="bottom", fontsize=6.8, color=c_coad, fontweight="bold")

    # Panel (b): Delta J-FTSD (lower / more negative is better)
    b3 = ax2.bar(x - w / 2, d_j_lock, w, yerr=s_j_lock, capsize=2.5, color=c_lock, edgecolor="white", linewidth=0.5)
    b4 = ax2.bar(x + w / 2, d_j_coad, w, yerr=s_j_coad, capsize=2.5, color=c_coad, edgecolor="white", linewidth=0.5)
    ax2.axhline(0.0, color="#555555", linestyle="--", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel(r"$\Delta$J-FTSD vs. Host ($\downarrow$)")
    ax2.set_title("(b) Joint Distributional Fidelity Shift (Lower is Better)")
    ax2.set_ylim(-0.125, 0.105)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    for rect, val in zip(b3, d_j_lock):
        va = "top" if val < 0 else "bottom"
        off = -0.006 if val < 0 else 0.006
        ax2.text(rect.get_x() + rect.get_width() / 2, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=6.6, color=c_lock, fontweight="bold")
    for rect, val in zip(b4, d_j_coad):
        va = "top" if val < 0 else "bottom"
        off = -0.006 if val < 0 else 0.006
        ax2.text(rect.get_x() + rect.get_width() / 2, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=6.6, color=c_coad, fontweight="bold")

    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    print("Saved ->", OUT_PDF)


if __name__ == "__main__":
    main()
