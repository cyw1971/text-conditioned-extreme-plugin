"""Visual & quantitative comparison of prototype kernel fidelity under:
  - f >= 2 (current: freezes f = 0, 1)
  - f >= 1 (unlocks f = 1, freezes only global DC f = 0)
Saves outputs/showcase_figures/fig_f1_vs_f2_plateau.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plugin.stft_utils import N_FRAME, N_FREQ, istft_1d, make_hann, stft_1d  # noqa: E402

OUT = ROOT / "outputs" / "showcase_figures"
TOPO_NAMES = {1: "Sharp Impulse", 2: "Skewed Surge", 3: "Double Peaks", 4: "Flat Plateau"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    DATA = ROOT / "data" / "synth-ex"
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    r_gt = tr_meta["r_gt"].astype(np.float32)
    valid = tr_meta["ev_valid"]
    centers = tr_meta["ev_center"]
    topos = tr_meta["ev_topology"]
    pols = tr_meta["ev_polarity"]
    amps = tr_meta["ev_amp"]

    win = make_hann(torch.device("cpu"))
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 3.8), facecolor="white")
    t_loc = np.arange(-20, 21)

    for col, topo in enumerate((1, 2, 3, 4)):
        # Collect up to 150 clean positive patches centered at ev_center
        patches = []
        for i in range(len(r_gt)):
            for j in range(valid.shape[1]):
                if valid[i, j] and int(topos[i, j]) == topo and int(pols[i, j]) == 1:
                    c = int(centers[i, j])
                    if 24 <= c <= 103 and abs(float(amps[i, j])) > 0.5:
                        p = r_gt[i, c - 20 : c + 21].copy()
                        p = p / max(abs(p).max(), 1e-4)
                        patches.append(p)
                        if len(patches) >= 150:
                            break
            if len(patches) >= 150:
                break
        mean_wav = np.mean(np.stack(patches, axis=0), axis=0)
        mean_wav = mean_wav / max(abs(mean_wav).max(), 1e-4)

        # Embed into 128-point canvas centered at t=64
        canvas_t = np.zeros((1, 128), dtype=np.float32)
        canvas_t[0, 64 - 20 : 64 + 21] = mean_wav
        S = stft_1d(torch.from_numpy(canvas_t), win)

        # Reconstruct f>=2 and f>=1
        S_f2 = S.clone(); S_f2[:, :2, :] = 0.0
        S_f1 = S.clone(); S_f1[:, :1, :] = 0.0
        w_f2 = istft_1d(S_f2, win)[0, 64 - 20 : 64 + 21].numpy()
        w_f1 = istft_1d(S_f1, win)[0, 64 - 20 : 64 + 21].numpy()

        # Energy retention (L2^2 ratio) & peak flatness error
        e_gt = float(np.sum(mean_wav ** 2))
        ret_f2 = float(np.sum(w_f2 ** 2) / e_gt)
        ret_f1 = float(np.sum(w_f1 ** 2) / e_gt)
        mae_f2 = float(np.mean(np.abs(w_f2 - mean_wav)))
        mae_f1 = float(np.mean(np.abs(w_f1 - mean_wav)))

        ax = axes[col]
        ax.plot(t_loc, mean_wav, color="#0f172a", lw=2.2, label="GT Mean Shape")
        ax.plot(t_loc, w_f2, color="#94a3b8", lw=1.8, ls="--", label=f"f ≥ 2 (E={ret_f2:.2f})")
        ax.plot(t_loc, w_f1, color="#dc2626", lw=2.0, alpha=0.92, label=f"f ≥ 1 (E={ret_f1:.2f})")
        ax.axhline(0, color="#cbd5e1", lw=0.7, ls=":")
        ax.set_ylim(-0.65, 1.18)
        ax.set_title(f"{TOPO_NAMES[topo]}\nMAE: {mae_f2:.3f} (f≥2) → {mae_f1:.3f} (f≥1)", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Relative Offset (steps)", fontsize=8.5)
        if col == 0:
            ax.set_ylabel("Normalized Amp", fontsize=9.5)
        ax.legend(fontsize=7.6, loc="lower center", frameon=False)
        ax.grid(alpha=0.22)
        print(f"{TOPO_NAMES[topo]:14s} | energy ret: f>=2 {ret_f2:.3f} -> f>=1 {ret_f1:.3f} | MAE: {mae_f2:.3f} -> {mae_f1:.3f}", flush=True)

    fig.suptitle("Effect of Unlocking Low-Frequency Bin f=1 on Local Morphology Reconstruction (DC f=0 Frozen)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_p = OUT / "fig_f1_vs_f2_plateau.png"
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
