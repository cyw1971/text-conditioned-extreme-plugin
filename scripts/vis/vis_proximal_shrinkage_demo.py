"""Quick CPU visual demo of PB-Flow-style 3-zone closed-form proximal residual shrinkage
vs. Raw SpecEX (baseline) and MainLobe on saved Synth-EX test_extreme waveforms.

Closed-form proximal step (PB-Flow, CVPR 2027):
    r_ctrl = r / (1 + alpha * w_bg)
where w_bg defines 3 spatial/temporal zones around the peak:
    - Core (|t - c| <= r_core)       : w_bg = 0.0  (free editing)
    - Band (r_core < |t - c| <= r_b) : w_bg = 0.5  (soft transition)
    - Background (|t - c| > r_b)     : w_bg = 1.0  (strong shrinkage toward host V0)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = Path(r"C:\Users\Chuya\.gemini\antigravity\brain\e572fcef-55ca-4981-a935-bd0f49e4c51a")


def proximal_shrink_3zone(x_sp: np.ndarray, x_v0: np.ndarray, alpha: float = 6.0, r_core: int = 8, r_band: int = 16) -> tuple[np.ndarray, np.ndarray]:
    r = x_sp - x_v0
    t = np.arange(len(r))
    # Estimate event center from max |residual|
    c = int(np.argmax(np.abs(r)))
    dist = np.abs(t - c)
    w_bg = np.where(dist <= r_core, 0.0, np.where(dist <= r_band, 0.5, 1.0))
    # Smooth slightly at zone boundaries
    kernel = np.array([0.2, 0.6, 0.2])
    w_bg = np.convolve(w_bg, kernel, mode="same")
    r_ctrl = r / (1.0 + alpha * w_bg)
    return x_v0 + r_ctrl, w_bg


def main() -> None:
    data = ROOT / "data" / "synth-ex"
    gt = np.load(data / "test_extreme_ts.npy").astype(np.float32)[:, :, 0]
    v0 = np.load(ROOT / "outputs" / "verbalts_qwen_host" / "gen_test_extreme.npy").astype(np.float32)
    base = np.load(ROOT / "outputs" / "synthex_unified_both" / "verbalts" / "gen_test_extreme_diff_lock_4_1.npy").astype(np.float32)
    ml = np.load(ROOT / "outputs" / "mainlobe_all_splits" / "verbalts" / "gen_test_extreme_mainlobe_1.0.npy").astype(np.float32)

    cases = [828, 800, 921, 521]
    t = np.arange(128)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2), dpi=170, facecolor="white")
    for ax, idx in zip(axes.flat, cases):
        px, w_bg = proximal_shrink_3zone(base[idx], v0[idx], alpha=6.0, r_core=7, r_band=15)
        # Shade the 3 zones lightly
        core_mask = w_bg < 0.25
        band_mask = (w_bg >= 0.25) & (w_bg < 0.75)
        ax.fill_between(t, -10, 10, where=core_mask, color="#fee2e2", alpha=0.35, label="Core (w=0)")
        ax.fill_between(t, -10, 10, where=band_mask, color="#fef3c7", alpha=0.38, label="Band (w=0.5)")

        y_lo = min(gt[idx].min(), v0[idx].min(), base[idx].min(), ml[idx].min()) - 0.4
        y_hi = max(gt[idx].max(), v0[idx].max(), base[idx].max(), ml[idx].max()) + 0.5
        ax.set_ylim(y_lo, y_hi)

        ax.plot(t, gt[idx], color="#0f172a", lw=2.0, label="GT (Synth-EX)")
        ax.plot(t, v0[idx], color="#64748b", lw=1.25, ls="--", label="V0 (Host)")
        ax.plot(t, base[idx], color="#ef4444", lw=1.2, ls=":", alpha=0.85, label="Raw SpecEX")
        ax.plot(t, px, color="#7c3aed", lw=1.9, alpha=0.95, label="Proximal 3-Zone (PB-Flow)")
        ax.plot(t, ml[idx], color="#059669", lw=1.9, alpha=0.92, label="MainLobe (unipolar)")

        ax.set_title(f"Case #{idx}: Proximal Shrinkage vs. MainLobe", fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Time Step", fontsize=9)
        ax.set_ylabel("Value", fontsize=9)
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, fontsize=8.4, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "Visual Demo: 3-Zone Closed-Form Proximal Residual Shrinkage  r' = r / (1 + α·w_bg)",
        fontsize=12.8, fontweight="bold", color="#0f172a", y=1.03,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_art = ART_DIR / "proximal_shrinkage_demo.png"
    out_repo = ROOT / "outputs" / "pulse_env_comp" / "proximal_shrinkage_demo.png"
    fig.savefig(out_art, bbox_inches="tight")
    fig.savefig(out_repo, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_art}")


if __name__ == "__main__":
    main()
