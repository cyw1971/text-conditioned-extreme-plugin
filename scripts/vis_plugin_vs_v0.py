"""Visualize Real GT vs VerbalTS V0 vs VerbalTS + Plugin waveforms."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synth-ex"
V0 = ROOT / "outputs" / "verbalts_host"
PLG = ROOT / "outputs" / "host120_v3_2_tlock2"
OUT = ROOT / "outputs" / "synthex_diag"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    t = np.arange(128)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.8), constrained_layout=True)

    # 1. Test-Extreme #0
    gt_ext = np.load(DATA / "test_extreme_ts.npy")[:, :, 0]
    v0_ext = np.load(V0 / "gen_test_extreme.npy")
    pl_ext = np.load(PLG / "gen_test_extreme.npy")
    ax = axes[0, 0]
    ax.plot(t, gt_ext[0], label="Real GT", color="#1b4f72", lw=1.8)
    ax.plot(t, v0_ext[0], label="VerbalTS V0", color="#95a5a6", lw=1.2, ls="--")
    ax.plot(t, pl_ext[0], label="VerbalTS + Plugin", color="#c0392b", lw=1.6)
    ax.set_title("Test-Extreme #0: GT vs V0 vs +Plugin", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 2. Test-Morph-Sub double peaks #2
    gt_sub = np.load(DATA / "test_morph_sub_ts.npy")[:, :, 0]
    v0_sub = np.load(V0 / "gen_test_morph_sub.npy")
    pl_sub = np.load(PLG / "gen_test_morph_sub.npy")
    meta_sub = np.load(DATA / "test_morph_sub_meta_gt.npz")
    dbl_idx = 0
    for i in range(len(gt_sub)):
        v = meta_sub["ev_valid"][i]
        if np.any(meta_sub["ev_topology"][i, v] == 3):
            dbl_idx = i
            break
    ax = axes[0, 1]
    ax.plot(t, gt_sub[dbl_idx], label="Real GT", color="#117864", lw=1.8)
    ax.plot(t, v0_sub[dbl_idx], label="VerbalTS V0", color="#95a5a6", lw=1.2, ls="--")
    ax.plot(t, pl_sub[dbl_idx], label="VerbalTS + Plugin", color="#d68910", lw=1.6)
    ax.set_title(f"Test-Morph-Sub #{dbl_idx} (double peaks): GT vs V0 vs +Plugin", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 3 & 4. Test-CF group 0: V0 vs +Plugin
    v0_cf = np.load(V0 / "gen_test_cf.npy")
    pl_cf = np.load(PLG / "gen_test_cf.npy")
    labels = ["0: none", "1: mild single", "2: mild double", "3: extreme double"]
    colors = ["#7f8c8d", "#2e86c1", "#117864", "#c0392b"]
    for lvl in range(4):
        axes[1, 0].plot(t, v0_cf[lvl], label=labels[lvl], color=colors[lvl], lw=1.4, alpha=0.85)
        axes[1, 1].plot(t, pl_cf[lvl], label=labels[lvl], color=colors[lvl], lw=1.5, alpha=0.9)
    axes[1, 0].set_title("Test-CF Group 0: VerbalTS V0 (4 edit levels)", fontsize=10.5)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)
    axes[1, 1].set_title("Test-CF Group 0: VerbalTS + Plugin (4 edit levels)", fontsize=10.5)
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle("V3.2 (t_lock=2): Balanced Extreme-Hit (81-86%) & Sub-Compliance (81-85%)", fontsize=11.5)
    out_png = OUT / "plugin_v3_2_tlock2_waveforms.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
