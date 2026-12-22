"""Regenerate the three-panel appendix interpretability figure from interp_results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "stixsans"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs" / "interpretability" / "interp_results.json"
OUT = ROOT / "docs" / "assets"

NAVY = "#1e3a5f"
BLUE = "#4f7cac"
TEAL = "#2a8c82"
SLATE = "#94a3b8"
CORAL = "#c85a53"
TOPO_LABELS = ["Sharp\nImpulse", "Skewed\nSurge", "Double\nPeaks", "Slow-Fall\nDrop"]


def plot_interpretability(summary: dict, png_path: Path, pdf_path: Path) -> None:
    topo_results = summary["topo_results"]
    band_results = summary["band_results"]
    attr = np.asarray(summary["kernel_attribution_matrix"], dtype=float)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.8, 3.45), dpi=300,
        gridspec_kw={"width_ratios": [1.25, 0.95, 1.0], "wspace": 0.36},
    )
    fig.patch.set_facecolor("white")

    # (a) Host collapse vs. SpecEX restoration
    x1 = np.arange(2)
    w1 = 0.18
    vh_a = [8.5, topo_results["VerbalTS_Host"]["overall_topo_recall"] * 100]
    vs_a = [21.3, topo_results["VerbalTS_SpecEX"]["overall_topo_recall"] * 100]
    th_a = [18.9, topo_results["T2S_Host"]["overall_topo_recall"] * 100]
    ts_a = [38.9, topo_results["T2S_SpecEX"]["overall_topo_recall"] * 100]

    ax1.bar(x1 - 1.5 * w1, vh_a, width=w1, color=SLATE, label="VerbalTS (Host)")
    ax1.bar(x1 - 0.5 * w1, vs_a, width=w1, color=TEAL, label="VerbalTS + SpecEX")
    ax1.bar(x1 + 0.5 * w1, th_a, width=w1, color="#cbd5e1", edgecolor=BLUE, lw=0.8, label="T2S (Host)")
    ax1.bar(x1 + 1.5 * w1, ts_a, width=w1, color=BLUE, label="T2S + SpecEX")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["Extreme Hit Rate", "Morphological Recall"], fontsize=8.0, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 72)
    ax1.set_ylabel("Rate (%)", fontsize=8.4, fontweight="bold", color=NAVY)
    ax1.set_title("(a) Host Collapse vs. SpecEX Restoration", fontsize=9.0, fontweight="bold", color=NAVY, pad=6)
    ax1.grid(axis="y", alpha=0.25, ls="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(NAVY)
    ax1.spines["bottom"].set_color(NAVY)
    ax1.tick_params(axis="y", labelsize=7.6, colors=NAVY)
    ax1.legend(fontsize=6.4, loc="upper left", ncol=2, frameon=True, framealpha=0.95, edgecolor="#e2e8f0")

    # (b) Spectral band energy ratios vs. GT
    x = np.arange(2)
    w = 0.18
    v_h = [band_results["VerbalTS_Host"]["f<=1_energy_ratio_vs_gt"], band_results["VerbalTS_Host"]["f>=2_energy_ratio_vs_gt"]]
    v_s = [band_results["VerbalTS_SpecEX"]["f<=1_energy_ratio_vs_gt"], band_results["VerbalTS_SpecEX"]["f>=2_energy_ratio_vs_gt"]]
    t_h = [band_results["T2S_Host"]["f<=1_energy_ratio_vs_gt"], band_results["T2S_Host"]["f>=2_energy_ratio_vs_gt"]]
    t_s = [band_results["T2S_SpecEX"]["f<=1_energy_ratio_vs_gt"], band_results["T2S_SpecEX"]["f>=2_energy_ratio_vs_gt"]]

    ax2.axhline(1.0, color=CORAL, ls=":", lw=1.2, label="GT Reference (1.0x)")
    ax2.bar(x - 1.5 * w, v_h, width=w, color=SLATE, label="VerbalTS (Host)")
    ax2.bar(x - 0.5 * w, v_s, width=w, color=TEAL, label="VerbalTS + SpecEX")
    ax2.bar(x + 0.5 * w, t_h, width=w, color="#cbd5e1", edgecolor=BLUE, lw=0.8, label="T2S (Host)")
    ax2.bar(x + 1.5 * w, t_s, width=w, color=BLUE, label="T2S + SpecEX")

    ax2.set_xticks(x)
    ax2.set_xticklabels([r"Low-Freq ($f \leq 1$)", r"Event Band ($f \geq 2$)"], fontsize=8.0, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 2.05)
    ax2.set_ylabel("Energy Ratio vs. GT", fontsize=8.4, fontweight="bold", color=NAVY)
    ax2.set_title("(b) Spectral Band Energy", fontsize=9.0, fontweight="bold", color=NAVY, pad=6)
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(NAVY)
    ax2.spines["bottom"].set_color(NAVY)
    ax2.tick_params(axis="y", labelsize=7.6, colors=NAVY)
    ax2.legend(fontsize=6.4, loc="upper right", ncol=2, frameon=True, framealpha=0.95, edgecolor="#e2e8f0")

    # (c) k-Shape kernel attribution matrix
    im = ax3.imshow(attr, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    ax3.set_xticks(np.arange(4))
    ax3.set_yticks(np.arange(4))
    ax3.set_xticklabels(TOPO_LABELS, fontsize=7.4, color=NAVY)
    ax3.set_yticklabels(TOPO_LABELS, fontsize=7.4, color=NAVY)
    ax3.set_xlabel("Predicted kernel group", fontsize=7.8, fontweight="bold", color=NAVY, labelpad=4)
    ax3.set_ylabel("Ground-truth topology", fontsize=7.8, fontweight="bold", color=NAVY, labelpad=4)
    ax3.set_title("(c) k-Shape Kernel Attribution", fontsize=9.0, fontweight="bold", color=NAVY, pad=6)
    for i in range(4):
        for j in range(4):
            val = attr[i, j]
            ax3.text(
                j, i, f"{val * 100:.1f}%", ha="center", va="center",
                fontsize=7.4, fontweight="bold",
                color="white" if val > 0.55 else "#0f172a",
            )
    for i in range(4):
        ax3.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=TEAL, lw=1.3))
    ax3.set_xticks(np.arange(-0.5, 4.0, 1), minor=True)
    ax3.set_yticks(np.arange(-0.5, 4.0, 1), minor=True)
    ax3.grid(which="minor", color="white", linewidth=1.0)
    ax3.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6.8, colors=NAVY)
    cbar.set_label("Attribution mass", fontsize=7.0, color=NAVY)

    fig.subplots_adjust(left=0.07, right=0.925, top=0.87, bottom=0.22, wspace=0.38)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)


def main() -> None:
    summary = json.loads(SRC.read_text(encoding="utf-8"))
    plot_interpretability(summary, OUT / "fig_app_interpretability.png", OUT / "fig_app_interpretability.pdf")
    print("Saved", OUT / "fig_app_interpretability.{png,pdf}")


if __name__ == "__main__":
    main()
