"""Regenerate docs/assets/kernel_composition.png with unipolar main-lobe projection
(dashed gray = raw high-pass f>=2 ISTFT, solid = unipolar main-lobe).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "src"), str(ROOT / "scripts" / "train"), str(ROOT / "scripts" / "eval"), str(ROOT / "scripts" / "archive")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from plugin.stft_utils import N_FRAME, N_FREQ, istft_1d, make_hann
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std

ART_DIR = Path(r"C:\Users\Chuya\.gemini\antigravity\brain\e572fcef-55ca-4981-a935-bd0f49e4c51a")
TOPO_NAMES = {1: "Sharp Impulse", 2: "Skewed Surge", 3: "Double Peaks", 4: "Slow-Fall Drop"}


def unipolar(w: np.ndarray) -> np.ndarray:
    sgn = 1.0 if w[np.argmax(np.abs(w))] >= 0 else -1.0
    return sgn * np.maximum(sgn * w, 0.0)


@torch.no_grad()
def main() -> None:
    device = torch.device("cpu")
    data_dir = ROOT / "data" / "synth-ex"
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    tr_meta = dict(np.load(data_dir / "train_meta_gt.npz"))
    te_meta = dict(np.load(data_dir / "test_extreme_meta_gt.npz"))
    te_x = np.load(data_dir / "test_extreme_ts.npy").astype(np.float32)[:, :, 0]
    q_te = torch.load(data_dir / "qwen_cache" / "test_extreme.pt", map_location="cpu", weights_only=False)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    kr, ki, k_pol, k_topo = knpz["kernels_real"], knpz["kernels_imag"], knpz["polarity"], knpz["topo"]
    plugin = KernelFixLSIHPlugin(
        kernels_real=kr, kernels_imag=ki, kernel_pol=k_pol, kernel_topo=k_topo,
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(ROOT / "outputs" / "lsih_kernel_fix" / "lsih_kfix.pt", map_location=device, weights_only=False))
    plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = 0.35
    plugin.tau_sub = 0.35

    win = make_hann(device)
    batch_n = 256
    t_idx = torch.full((batch_n,), 4, dtype=torch.long)
    x0_b = torch.from_numpy(te_x[:batch_n])
    qf_b, qm_b = q_te["feats"][:batch_n], q_te["masks"][:batch_n]

    # Collect per-segment composed prototype waveform & weights using KernelFix
    out = plugin(x0_b, t_idx, qf_b, qm_b)
    ip = out["intent_pred"]
    y_ev = out["Y_ev"]  # (B, 15, 33)
    full_hp = torch.complex(
        torch.cat([torch.zeros(batch_n, 2, N_FRAME), y_ev.real], dim=1),
        torch.cat([torch.zeros(batch_n, 2, N_FRAME), y_ev.imag], dim=1),
    )
    wav_hp = istft_1d(full_hp, win).numpy()  # (B, 128)
    w_k_all = out["w_k"].numpy() if "w_k" in out else None  # (B, 3, K)
    gam_all = out["gammas"].numpy() if "gammas" in out else np.zeros((batch_n, 3))
    dt_all = out["dt"].numpy() if "dt" in out else np.zeros((batch_n, 3))

    # Pick cleanest positive sample per topology using correlation with unipolar waveform
    chosen = {}
    for topo in (1, 2, 3, 4):
        cands = []
        for i in range(batch_n):
            for j in range(te_meta["ev_valid"].shape[1]):
                if te_meta["ev_valid"][i, j] and int(te_meta["ev_topology"][i, j]) == topo and int(te_meta["ev_polarity"][i, j]) == 1:
                    c = int(te_meta["ev_center"][i, j])
                    seg = min(2, int(c * 3 / 128.0))
                    lo, hi = max(0, c - 20), min(128, c + 21)
                    r_seg = te_meta["r_gt"][i, lo:hi]
                    p_seg = unipolar(wav_hp[i, lo:hi])
                    if np.max(np.abs(p_seg)) < 0.35 or np.max(np.abs(r_seg)) < 0.35:
                        continue
                    corr = float(np.dot(r_seg, p_seg) / (np.linalg.norm(r_seg) * np.linalg.norm(p_seg) + 1e-6))
                    cands.append((corr, i, seg, c))
        cands.sort(key=lambda z: -z[0])
        chosen[topo] = cands[0][1:] if cands else (0, 1, 64)

    fig = plt.figure(figsize=(16.0, 8.6), facecolor="white")
    gs = gridspec.GridSpec(3, 4, height_ratios=[0.95, 1.0, 1.48], hspace=0.52, wspace=0.32)

    rep_k = [[k for k in range(len(kr)) if int(k_topo[k]) == topo and int(k_pol[k]) == 1][0] for topo in (1, 2, 3, 4)]

    # Row 0: STFT magnitude heatmaps (15x9)
    # Row 1: Unit Prototype ISTFT — dashed raw high-pass vs solid unipolar main-lobe
    for col, (topo, k) in enumerate(zip((1, 2, 3, 4), rep_k)):
        kc = torch.complex(plugin.kernels_r[k].cpu(), plugin.kernels_i[k].cpu())
        mag = kc.abs().numpy()
        ax_m = fig.add_subplot(gs[0, col])
        ax_m.imshow(mag, aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
        ax_m.set_title(f"K{k}: {TOPO_NAMES[topo]} (+)\nSTFT |P_k| (15×9)", fontsize=9.8, fontweight="bold", color="#0f172a")
        ax_m.set_yticks([0, 7, 14]); ax_m.set_yticklabels(["f=2", "f=9", "f=16"], fontsize=8)
        ax_m.set_xticks([0, 4, 8]); ax_m.set_xticklabels(["-4", "0", "+4"], fontsize=8)
        if col == 0:
            ax_m.set_ylabel("Freq Bin", fontsize=9)

        canvas = torch.zeros(1, N_FREQ, N_FRAME, dtype=torch.complex64)
        canvas[0, 2:, 12:21] = kc
        wav_k = istft_1d(canvas, win)[0].numpy()[64 - 20 : 64 + 21]
        wav_u = unipolar(wav_k)
        t_loc = np.arange(-20, 21)
        ax_w = fig.add_subplot(gs[1, col])
        ax_w.plot(t_loc, wav_k, color="#94a3b8", lw=1.2, ls="--", label="Raw f≥2 ISTFT")
        ax_w.plot(t_loc, wav_u, color="#059669", lw=2.1, label="MainLobe (unipolar)")
        ax_w.fill_between(t_loc, 0, wav_u, color="#a7f3d0", alpha=0.45)
        ax_w.axhline(0, color="#64748b", lw=0.7, ls=":")
        ax_w.set_ylim(-0.85, 1.15)
        ax_w.set_title(f"Unit Prototype P_{k} (MainLobe)", fontsize=9, color="#334155")
        ax_w.set_xlabel("Relative Offset (steps)", fontsize=8)
        if col == 0:
            ax_w.set_ylabel("Unit Amp", fontsize=9)
            ax_w.legend(fontsize=6.9, loc="lower left", frameon=False)
        ax_w.grid(alpha=0.2)

    # Row 2: Composed Event Residual — GT vs raw high-pass (dashed gray) vs unipolar main-lobe (solid red/green)
    for col, topo in enumerate((1, 2, 3, 4)):
        idx_s, seg_s, c_gt = chosen[topo]
        ax = fig.add_subplot(gs[2, col])
        lo, hi = max(0, c_gt - 24), min(128, c_gt + 25)
        t_ax = np.arange(lo, hi)
        r_gt = te_meta["r_gt"][idx_s, lo:hi]
        raw_p = wav_hp[idx_s, lo:hi]
        uni_p = unipolar(raw_p)
        ax.plot(t_ax, r_gt, color="#0f172a", lw=2.0, label="GT Residual")
        ax.plot(t_ax, raw_p, color="#94a3b8", lw=1.25, ls="--", label="Raw f≥2 (sidelobes)")
        ax.plot(t_ax, uni_p, color="#059669", lw=2.1, label="MainLobe (unipolar)")
        ax.axhline(0, color="#64748b", lw=0.7, ls=":")
        ax.set_title(f"{TOPO_NAMES[topo]} (#{idx_s})", fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Time Step", fontsize=8.5)
        if col == 0:
            ax.set_ylabel("Event Residual", fontsize=9)
            ax.legend(fontsize=7.3, loc="upper left", frameon=False)
        ax.grid(alpha=0.22)

    fig.suptitle(
        "Multi-Kernel STFT Prototype Bank & Unipolar Main-Lobe Composition (Synth-EX)",
        fontsize=13.5, fontweight="bold", color="#0f172a", y=0.985,
    )
    out_docs = ROOT / "docs" / "assets" / "kernel_composition.png"
    out_art = ART_DIR / "kernel_composition_mainlobe.png"
    fig.savefig(out_docs, dpi=200, bbox_inches="tight")
    fig.savefig(out_art, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_docs}\nSaved -> {out_art}", flush=True)


if __name__ == "__main__":
    main()
