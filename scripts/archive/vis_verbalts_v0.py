"""Visualize VerbalTS V0 baseline waveforms vs Synth-EX Ground Truth."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synth-ex"
V0 = ROOT / "outputs" / "verbalts_host"
OUT = ROOT / "outputs" / "synthex_diag"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    t = np.arange(128)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.8), constrained_layout=True)

    # 1. Test-Extreme sample 0
    gt_ext = np.load(DATA / "test_extreme_ts.npy")[:, :, 0]
    gen_ext = np.load(V0 / "gen_test_extreme.npy")
    caps_ext = np.load(DATA / "test_extreme_text_caps.npy", allow_pickle=True)
    ax = axes[0, 0]
    ax.plot(t, gt_ext[0], label="Real GT", color="#1b4f72", lw=1.8)
    ax.plot(t, gen_ext[0], label="VerbalTS V0", color="#c0392b", lw=1.4, alpha=0.9)
    ax.set_title("Test-Extreme #0: GT vs VerbalTS V0", fontsize=10.5)
    ax.text(0.02, 0.03, str(caps_ext[0])[:95] + "...", transform=ax.transAxes, fontsize=7, color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.75))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 2. Test-Morph-Sub double peaks sample
    gt_sub = np.load(DATA / "test_morph_sub_ts.npy")[:, :, 0]
    gen_sub = np.load(V0 / "gen_test_morph_sub.npy")
    meta_sub = np.load(DATA / "test_morph_sub_meta_gt.npz")
    caps_sub = np.load(DATA / "test_morph_sub_text_caps.npy", allow_pickle=True)
    dbl_idx = 0
    for i in range(len(gt_sub)):
        v = meta_sub["ev_valid"][i]
        if np.any(meta_sub["ev_topology"][i, v] == 3):
            dbl_idx = i
            break
    ax = axes[0, 1]
    ax.plot(t, gt_sub[dbl_idx], label="Real GT", color="#117864", lw=1.8)
    ax.plot(t, gen_sub[dbl_idx], label="VerbalTS V0", color="#c0392b", lw=1.4, alpha=0.9)
    ax.set_title(f"Test-Morph-Sub #{dbl_idx} (double peaks): GT vs V0", fontsize=10.5)
    ax.text(0.02, 0.03, str(caps_sub[dbl_idx])[:95] + "...", transform=ax.transAxes, fontsize=7, color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.75))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 3. Test-CF group 0: Real GT 4 levels
    gt_cf = np.load(DATA / "test_cf_ts.npy")[:, :, 0]
    gen_cf = np.load(V0 / "gen_test_cf.npy")
    labels = ["0: none", "1: mild single", "2: mild double", "3: extreme double"]
    colors = ["#7f8c8d", "#2e86c1", "#117864", "#c0392b"]
    for lvl in range(4):
        axes[1, 0].plot(t, gt_cf[lvl], label=labels[lvl], color=colors[lvl], lw=1.6)
        axes[1, 1].plot(t, gen_cf[lvl], label=labels[lvl], color=colors[lvl], lw=1.4, alpha=0.85)
    axes[1, 0].set_title("Test-CF Group 0: Real GT (4 edit levels)", fontsize=10.5)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)
    axes[1, 1].set_title("Test-CF Group 0: VerbalTS V0 (4 edit levels)", fontsize=10.5)
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle("V0 Baseline Diagnosis: VerbalTS (40 ep) captures coarse trend, blurs spikes & leaks noise", fontsize=12)
    out_png = OUT / "verbalts_v0_waveforms.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
