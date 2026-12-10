"""Visualize Synth-EX samples and 4-level counterfactual quads."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synth-ex"
OUT = ROOT / "outputs" / "synthex_diag"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    ext_ts = np.load(DATA / "test_extreme_ts.npy")[:, :, 0]
    ext_meta = np.load(DATA / "test_extreme_meta_gt.npz")
    sub_ts = np.load(DATA / "test_morph_sub_ts.npy")[:, :, 0]
    sub_meta = np.load(DATA / "test_morph_sub_meta_gt.npz")
    cf_ts = np.load(DATA / "test_cf_ts.npy")[:, :, 0]
    cf_meta = np.load(DATA / "test_cf_meta_gt.npz")
    cf_caps = np.load(DATA / "test_cf_text_caps.npy", allow_pickle=True)

    t = np.arange(128)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), constrained_layout=True)

    # Panel 1: Extreme example + residual
    ax = axes[0, 0]
    idx = 0
    ax.plot(t, ext_ts[idx], label="x(t) observed", color="#1b4f72", lw=1.8)
    ax.plot(t, ext_meta["b_gt"][idx], label="b_gt(t) trend+season", color="#7f8c8d", ls="--", lw=1.2)
    ax.plot(t, ext_meta["r_gt"][idx], label="r_gt(t) event residual", color="#c0392b", lw=1.4, alpha=0.85)
    ax.axhline(1.80, color="#c0392b", ls=":", lw=1.0, label=r"$\theta_{\mathrm{ext}}=1.80$")
    ax.axhline(0.45, color="#d68910", ls=":", lw=1.0, label=r"$\theta_{\mathrm{vis}}=0.45$")
    ax.set_title("Test-Extreme: Heavy-tailed event over trend+season", fontsize=10.5)
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel 2: Sub-threshold fine morphology example (double peaks / skewed)
    ax = axes[0, 1]
    # Pick a sample with double_peaks (topology == 3)
    double_idx = 0
    for i in range(len(sub_ts)):
        v = sub_meta["ev_valid"][i]
        if np.any(sub_meta["ev_topology"][i, v] == 3):
            double_idx = i
            break
    ax.plot(t, sub_ts[double_idx], label="x(t) observed", color="#117864", lw=1.8)
    ax.plot(t, sub_meta["b_gt"][double_idx], label="b_gt(t) trend+season", color="#7f8c8d", ls="--", lw=1.2)
    ax.plot(t, sub_meta["r_gt"][double_idx], label="r_gt(t) sub-threshold", color="#d68910", lw=1.4)
    ax.axhline(1.80, color="#c0392b", ls=":", lw=1.0, label=r"$\theta_{\mathrm{ext}}=1.80$")
    ax.axhline(0.45, color="#d68910", ls=":", lw=1.0, label=r"$\theta_{\mathrm{vis}}=0.45$")
    ax.set_title("Test-Morph-Sub: Visible sub-threshold morphology", fontsize=10.5)
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel 3 & 4: Counterfactual 4-level quad (group 0)
    labels = ["0: none", "1: mild single", "2: mild double", "3: extreme double"]
    colors = ["#7f8c8d", "#2e86c1", "#117864", "#c0392b"]
    for lvl in range(4):
        axes[1, 0].plot(t, cf_ts[lvl], label=labels[lvl], color=colors[lvl], lw=1.6, alpha=0.9)
        axes[1, 1].plot(t, cf_meta["r_gt"][lvl], label=labels[lvl], color=colors[lvl], lw=1.6, alpha=0.9)

    axes[1, 0].set_title("Test-CF (Full series): Same background, 4 edit levels", fontsize=10.5)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].axhline(1.80, color="#c0392b", ls=":", lw=1.0)
    axes[1, 1].axhline(0.45, color="#d68910", ls=":", lw=1.0)
    axes[1, 1].set_title("Test-CF (Residual r_gt): Sub-threshold vs Exceedance", fontsize=10.5)
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle("Synth-EX Benchmark Overview (L=128, context-aligned events, dual thresholds)", fontsize=12.5)
    out_png = OUT / "synthex_overview.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Wrote {out_png}")
    print("Sample CF captions:")
    for k in range(4):
        print(f"  [{k}] {cf_caps[k]}")


if __name__ == "__main__":
    main()
