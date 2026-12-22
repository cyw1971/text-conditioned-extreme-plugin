"""Plot compact 2-panel statistical figure for the Spectral-Regime Breakdown
(HF-Dominated vs. LF-Coupled extremes across all 4 real-world benchmarks, VerbalTS).
Saves to docs/assets/fig_stratified_hf_lf.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
IN_JSON = ROOT / "outputs" / "real_stratified_hf_lf.json"
OUT_PDF = ROOT / "docs" / "assets" / "fig_stratified_hf_lf.pdf"


def main() -> None:
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    datasets = ["Traffic", "Precipitation", "HH-Power", "Grid-Freq"]
    short_names = ["Traffic", "Precip.", "HH-Power", "Grid-Freq"]

    # Extract Host vs SpecEX (Host-Co-Adapted) for HF_dom and LF_coupled
    hf_ext_h, hf_ext_s = [], []
    lf_ext_h, lf_ext_s = [], []
    hf_seg_h, hf_seg_s = [], []
    lf_seg_h, lf_seg_s = [], []
    hf_pcts = []

    for d in datasets:
        n_hf = data[d]["HF_dom"]["Host"]["n"]
        n_lf = data[d]["LF_coupled"]["Host"]["n"]
        hf_pcts.append(100.0 * n_hf / (n_hf + n_lf))

        hf_ext_h.append(data[d]["HF_dom"]["Host"]["Ext-Hit"] * 100)
        hf_ext_s.append(data[d]["HF_dom"]["CoAdapted"]["Ext-Hit"] * 100)
        lf_ext_h.append(data[d]["LF_coupled"]["Host"]["Ext-Hit"] * 100)
        lf_ext_s.append(data[d]["LF_coupled"]["CoAdapted"]["Ext-Hit"] * 100)

        hf_seg_h.append(data[d]["HF_dom"]["Host"]["Seg-Acc"] * 100)
        hf_seg_s.append(data[d]["HF_dom"]["CoAdapted"]["Seg-Acc"] * 100)
        lf_seg_h.append(data[d]["LF_coupled"]["Host"]["Seg-Acc"] * 100)
        lf_seg_s.append(data[d]["LF_coupled"]["CoAdapted"]["Seg-Acc"] * 100)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.2,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.25), constrained_layout=True)
    x = np.arange(len(datasets))
    w = 0.19

    c_hf_h = "#9EB7CC"
    c_hf_s = "#1F5A8A"
    c_lf_h = "#F2BFA6"
    c_lf_s = "#D65A31"

    # Panel (a): Ext-Hit (%)
    ax1.bar(x - 1.5 * w, hf_ext_h, w, color=c_hf_h, edgecolor="white", linewidth=0.4, label="HF-Dom (Host)")
    ax1.bar(x - 0.5 * w, hf_ext_s, w, color=c_hf_s, edgecolor="white", linewidth=0.4, label="HF-Dom (+SpecEX)")
    ax1.bar(x + 0.5 * w, lf_ext_h, w, color=c_lf_h, edgecolor="white", linewidth=0.4, label="LF-Coupled (Host)")
    ax1.bar(x + 1.5 * w, lf_ext_s, w, color=c_lf_s, edgecolor="white", linewidth=0.4, label="LF-Coupled (+SpecEX)")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{n}\n({p:.0f}% HF)" for n, p in zip(short_names, hf_pcts)])
    ax1.set_ylabel("Ext-Hit (%) ↑")
    ax1.set_ylim(70, 105)
    ax1.set_title("(a) Extreme Threshold Hit Rate by Spectral Regime")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel (b): Seg-Acc (%)
    ax2.bar(x - 1.5 * w, hf_seg_h, w, color=c_hf_h, edgecolor="white", linewidth=0.4)
    ax2.bar(x - 0.5 * w, hf_seg_s, w, color=c_hf_s, edgecolor="white", linewidth=0.4)
    ax2.bar(x + 0.5 * w, lf_seg_h, w, color=c_lf_h, edgecolor="white", linewidth=0.4)
    ax2.bar(x + 1.5 * w, lf_seg_s, w, color=c_lf_s, edgecolor="white", linewidth=0.4)

    # Annotate deltas on SpecEX bars
    for i in range(len(datasets)):
        dhf = hf_seg_s[i] - hf_seg_h[i]
        dlf = lf_seg_s[i] - lf_seg_h[i]
        ax2.text(x[i] - 0.5 * w, hf_seg_s[i] + 1.5, f"+{dhf:.1f}", ha="center", va="bottom", fontsize=6.4, color=c_hf_s, fontweight="bold")
        if lf_seg_s[i] > 0:
            ax2.text(x[i] + 1.5 * w, lf_seg_s[i] + 1.5, f"+{dlf:.1f}", ha="center", va="bottom", fontsize=6.4, color=c_lf_s, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{n}\n({p:.0f}% HF)" for n, p in zip(short_names, hf_pcts)])
    ax2.set_ylabel("Seg-Acc (%) ↑")
    ax2.set_ylim(0, 98)
    ax2.set_title("(b) Target-Window Localization Accuracy (pp Gain)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, edgecolor="#DDDDDD", handlelength=1.2, columnspacing=0.8)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    print("Saved ->", OUT_PDF)


if __name__ == "__main__":
    main()
