"""STFT real/imag of the 1-peak vs 2-peak pair, and the cell-wise delta.

No text. Affine oracle: if α=1, then β = X_double - X_single.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ours.stft_space import STFTConfig, make_window, stft_coeff

DATA = Path(r"C:\Users\Chuya\Desktop\ts-sae-control\vendor\Verbalts_SAE\datasets\synth-u")
OUT = ROOT / "outputs" / "proposal_figs"
BEFORE_I = 3851
DONOR_I = 1673
LENGTH = 128
N_FFT = 32
HOP = 4
BEG_FRAMES = 11
KEEP_LOW = 2


def load_curve(idx: int) -> np.ndarray:
    series = np.load(DATA / "test_ts.npy")
    if series.ndim == 3:
        series = series[..., 0]
    return series[idx].astype(np.float32)


def spec(curve: np.ndarray, cfg: STFTConfig) -> np.ndarray:
    x = torch.from_numpy(curve).unsqueeze(0)
    window = make_window(cfg.n_fft, x.device, x.dtype)
    return stft_coeff(x, window, cfg)[0].cpu().numpy()


def region(arr: np.ndarray, beg: bool) -> np.ndarray:
    if beg:
        return arr[KEEP_LOW:, :BEG_FRAMES]
    rest = np.ones(arr.shape, dtype=bool)
    rest[KEEP_LOW:, :BEG_FRAMES] = False
    return arr[rest]


def summarize(name: str, grid: np.ndarray) -> dict:
    mag = np.abs(grid)
    return {
        "mean": float(np.mean(grid)),
        "std": float(np.std(grid)),
        "abs_mean": float(np.mean(mag)),
        "abs_max": float(np.max(mag)),
        "p90": float(np.quantile(mag, 0.9)),
        "beg_abs_mean": float(np.mean(np.abs(region(grid, True)))),
        "beg_abs_max": float(np.max(np.abs(region(grid, True)))),
        "rest_abs_mean": float(np.mean(np.abs(region(grid, False)))),
    }


def heatmap(ax, grid, title, vmax, cmap="coolwarm"):
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.axvline(BEG_FRAMES - 0.5, color="#222", ls="--", lw=0.9)
    ax.add_patch(
        plt.Rectangle((-0.5, KEEP_LOW - 0.5), BEG_FRAMES, grid.shape[0] - KEEP_LOW, fill=False, lw=1.2, color="#1b4f72")
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("frame τ")
    ax.set_ylabel("freq f")
    return im


def main() -> None:
    cfg = STFTConfig(LENGTH, N_FFT, HOP)
    xs = load_curve(BEFORE_I)
    xd = load_curve(DONOR_I)
    Xs = spec(xs, cfg)
    Xd = spec(xd, cfg)
    dRe = Xd.real - Xs.real
    dIm = Xd.imag - Xs.imag
    dC = Xd - Xs
    ratio = np.abs(Xd) / np.maximum(np.abs(Xs), 1e-6)

    # Oracle affine under current parameterization: real α, complex β.
    # Fit per cell: min_α |α Xs - Xd|^2  => α = Re(Xd conj(Xs)) / |Xs|^2, then β = Xd - α Xs.
    denom = np.abs(Xs) ** 2 + 1e-8
    alpha_ls = (Xd.real * Xs.real + Xd.imag * Xs.imag) / denom
    beta_ls = Xd - alpha_ls * Xs

    vmax_re = float(np.quantile(np.abs(np.stack([Xs.real, Xd.real, dRe])), 0.98))
    vmax_im = float(np.quantile(np.abs(np.stack([Xs.imag, Xd.imag, dIm])), 0.98))
    vmax_d = max(vmax_re, vmax_im)

    fig, axes = plt.subplots(3, 3, figsize=(12.4, 10.2), constrained_layout=True)
    heatmap(axes[0, 0], Xs.real, "Re  |  1 peak (beginning)", vmax_d)
    heatmap(axes[0, 1], Xd.real, "Re  |  2 peaks (beginning)", vmax_d)
    heatmap(axes[0, 2], dRe, "ΔRe = Re₂ − Re₁   (= β_r if α=1)", vmax_d)
    heatmap(axes[1, 0], Xs.imag, "Im  |  1 peak", vmax_d)
    heatmap(axes[1, 1], Xd.imag, "Im  |  2 peaks", vmax_d)
    heatmap(axes[1, 2], dIm, "ΔIm = Im₂ − Im₁   (= β_i if α=1)", vmax_d)
    heatmap(axes[2, 0], np.abs(Xs), "|X|  |  1 peak", float(np.quantile(np.abs(Xs), 0.98)), cmap="YlOrRd")
    heatmap(axes[2, 1], np.abs(Xd), "|X|  |  2 peaks", float(np.quantile(np.abs(Xd), 0.98)), cmap="YlOrRd")
    heatmap(axes[2, 2], np.abs(dC), "|ΔX| = |β| if α=1", float(np.quantile(np.abs(dC), 0.98)), cmap="YlOrRd")
    for ax in axes[2, :2]:
        ax.images[0].set_clim(0, None)
    fig.suptitle(
        "STFT cells, no text  |  test 3851 (1 peak @ t=7) → 1673 (2 peaks @ t=12,23)\n"
        "blue box = beginning mid/high  f≥2, τ<11",
        fontsize=12,
    )
    fig.savefig(OUT / "stft_real_imag_delta.png", dpi=160)
    fig.savefig(OUT / "stft_real_imag_delta.pdf")

    top = np.dstack([np.abs(dC), np.arange(dC.size).reshape(dC.shape) * 0])
    flat = np.abs(dC).ravel()
    order = np.argsort(-flat)[:12]
    top_cells = []
    n_frame = dC.shape[1]
    for idx in order:
        f, tau = divmod(int(idx), n_frame)
        top_cells.append(
            {
                "f": f,
                "tau": int(tau),
                "in_beg_box": bool(f >= KEEP_LOW and tau < BEG_FRAMES),
                "dRe": float(dRe[f, tau]),
                "dIm": float(dIm[f, tau]),
                "abs": float(flat[idx]),
                "Re1": float(Xs.real[f, tau]),
                "Im1": float(Xs.imag[f, tau]),
                "Re2": float(Xd.real[f, tau]),
                "Im2": float(Xd.imag[f, tau]),
                "alpha_ls": float(alpha_ls[f, tau]),
                "beta_r_ls": float(beta_ls.real[f, tau]),
                "beta_i_ls": float(beta_ls.imag[f, tau]),
            }
        )

    summary = {
        "transform": "STFT (scheme C), not CWT",
        "n_fft": N_FFT,
        "hop": HOP,
        "n_freq": int(cfg.n_freq),
        "n_frame": int(cfg.n_frame),
        "indices": {"single": BEFORE_I, "double": DONOR_I},
        "peaks": {"single": [7], "double": [12, 23]},
        "real": {"single": summarize("Re1", Xs.real), "double": summarize("Re2", Xd.real), "delta": summarize("dRe", dRe)},
        "imag": {"single": summarize("Im1", Xs.imag), "double": summarize("Im2", Xd.imag), "delta": summarize("dIm", dIm)},
        "complex_delta": summarize("dC", dC),
        "oracle_alpha1_beta_is_delta": {
            "beg_mean_|β|": float(np.mean(np.abs(dC[KEEP_LOW:, :BEG_FRAMES]))),
            "beg_max_|β|": float(np.max(np.abs(dC[KEEP_LOW:, :BEG_FRAMES]))),
            "rest_mean_|β|": float(np.mean(np.abs(region(dC, False)))),
            "current_tanh_β_cap": 0.5,
            "frac_beg_cells_|β|_gt_0.5": float(np.mean(np.abs(dC[KEEP_LOW:, :BEG_FRAMES]) > 0.5)),
            "frac_beg_cells_|β|_gt_0.1": float(np.mean(np.abs(dC[KEEP_LOW:, :BEG_FRAMES]) > 0.1)),
        },
        "least_squares_real_alpha_then_beta": {
            "beg_alpha_mean": float(np.mean(alpha_ls[KEEP_LOW:, :BEG_FRAMES])),
            "beg_alpha_std": float(np.std(alpha_ls[KEEP_LOW:, :BEG_FRAMES])),
            "beg_mean_|β_ls|": float(np.mean(np.abs(beta_ls[KEEP_LOW:, :BEG_FRAMES]))),
            "note": "α real per cell; leftover is still a complex shift. Phase change cannot be done by α alone.",
        },
        "top_delta_cells": top_cells,
        "dc_nyquist_imag_single": [float(Xs.imag[0].mean()), float(Xs.imag[-1].mean())],
        "dc_nyquist_imag_double": [float(Xd.imag[0].mean()), float(Xd.imag[-1].mean())],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stft_real_imag_delta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("wrote", OUT / "stft_real_imag_delta.png", flush=True)


if __name__ == "__main__":
    main()
