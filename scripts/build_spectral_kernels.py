"""Offline Unit-Prominence Local STFT Kernel Extractor for Synth-EX.

Extracts center-aligned, mid/high-frequency (f >= 2) complex STFT kernels of shape
(n_freq_ev, W_loc) = (15, 9) from Synth-EX training residuals, normalized to unit
time-domain peak amplitude max|ISTFT(P_hat)| = 1, and clusters them into K kernels
per (topology, polarity) using K-Means.

Also verifies ISTFT round-trip energy preservation (no overlap-add cancellation).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import istft as scipy_istft
from scipy.signal import stft as scipy_stft

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthex.generator import LENGTH, TOPO_DOUBLE, TOPO_PLATEAU, TOPO_SHARP, TOPO_SKEWED

DATA = ROOT / "data" / "synth-ex"
OUT = ROOT / "outputs" / "spectral_kernels"

N_FFT = 32
HOP = 4
W_LOC = 9  # 9 frames centered at event peak frame (~36 time steps)
HALF_W = W_LOC // 2
K_PER_TOPO = 2  # 2 sub-shapes per (topology, polarity) => 16 kernels total


def compute_stft(x: np.ndarray) -> np.ndarray:
    """x: (L,) -> complex (17, 33)."""
    _, _, Z = scipy_stft(
        x.astype(np.float32),
        nperseg=N_FFT,
        noverlap=N_FFT - HOP,
        nfft=N_FFT,
        window="hann",
        boundary="zeros",
        padded=True,
    )
    return Z


def compute_istft(Z: np.ndarray) -> np.ndarray:
    """Z: (17, 33) -> real (L,)."""
    _, x = scipy_istft(
        Z,
        nperseg=N_FFT,
        noverlap=N_FFT - HOP,
        nfft=N_FFT,
        window="hann",
        input_onesided=True,
        boundary=True,
    )
    return x[:LENGTH].astype(np.float32)


def kmeans_numpy(X: np.ndarray, k: int, n_iter: int = 30, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=k, replace=False)
    centers = X[idx].copy()
    for _ in range(n_iter):
        dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=1)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centers[c] = X[mask].mean(axis=0)
    return centers


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = np.load(DATA / "train_meta_gt.npz")
    r_gt = meta["r_gt"]
    valid = meta["ev_valid"]
    topos = meta["ev_topology"]
    pols = meta["ev_polarity"]
    centers = meta["ev_center"]

    # Collect unit-normalized (15, 9) complex patches grouped by (topo, polarity)
    buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    for i in range(len(r_gt)):
        # Also compute per-bin std on training residuals later; here extract clean single-event patches
        for j in range(valid.shape[1]):
            if not valid[i, j]:
                continue
            topo = int(topos[i, j])
            pol = int(pols[i, j])
            c = int(centers[i, j])
            tau_c = int(round(c / HOP))
            if tau_c - HALF_W < 0 or tau_c + HALF_W + 1 > 33:
                continue
            # Isolate residual around center to avoid neighbor event bleed
            r_iso = r_gt[i].copy()
            mask_win = np.zeros(LENGTH, dtype=np.float32)
            lo = max(0, c - 16)
            hi = min(LENGTH, c + 17)
            mask_win[lo:hi] = 1.0
            r_iso = r_iso * mask_win
            peak = float(np.max(np.abs(r_iso)))
            if peak < 1e-4:
                continue
            r_unit = r_iso / peak  # unit prominence in time domain!
            Z = compute_stft(r_unit)  # (17, 33)
            patch = Z[2:, tau_c - HALF_W : tau_c + HALF_W + 1]  # (15, 9) complex
            buckets.setdefault((topo, pol), []).append(patch)
            if len(buckets[(topo, pol)]) >= 400:
                pass

    kernels = []
    kernel_meta = []
    recon_ratios = []

    for topo in (TOPO_SHARP, TOPO_SKEWED, TOPO_DOUBLE, TOPO_PLATEAU):
        for pol in (1, -1):
            patches = buckets.get((topo, pol), [])
            if len(patches) < K_PER_TOPO:
                continue
            arr = np.stack(patches[:600], axis=0)  # (M, 15, 9)
            flat = np.concatenate([arr.real.reshape(len(arr), -1), arr.imag.reshape(len(arr), -1)], axis=1)
            centers_km = kmeans_numpy(flat, K_PER_TOPO, n_iter=30, seed=0)
            for k_idx in range(K_PER_TOPO):
                c_vec = centers_km[k_idx]
                half = c_vec.size // 2
                P_c = c_vec[:half].reshape(15, W_LOC) + 1j * c_vec[half:].reshape(15, W_LOC)

                # Place at center frame tau=16 of a blank 17x33 canvas and check ISTFT peak preservation
                canvas = np.zeros((17, 33), dtype=np.complex64)
                canvas[2:, 16 - HALF_W : 16 + HALF_W + 1] = P_c
                wav = compute_istft(canvas)
                wav_peak = float(np.max(np.abs(wav)))
                # Re-normalize P_c so max|ISTFT(P_c)| == 1.0 exactly
                if wav_peak > 1e-6:
                    P_c = P_c / wav_peak
                    canvas[2:, 16 - HALF_W : 16 + HALF_W + 1] = P_c
                    wav_norm = compute_istft(canvas)
                    # Check STFT(ISTFT(canvas)) energy retention
                    Z_rt = compute_stft(wav_norm)
                    retention = float(np.linalg.norm(Z_rt[2:, 16 - HALF_W : 16 + HALF_W + 1]) / (np.linalg.norm(P_c) + 1e-8))
                    recon_ratios.append(retention)

                kernels.append(P_c.astype(np.complex64))
                kernel_meta.append({"topo": topo, "polarity": pol, "sub_id": k_idx})

    kernel_stack = np.stack(kernels, axis=0)  # (K, 15, 9) complex64
    np.savez(
        OUT / "unit_kernels_15x9.npz",
        kernels_real=kernel_stack.real,
        kernels_imag=kernel_stack.imag,
        topo=np.array([m["topo"] for m in kernel_meta], dtype=np.int8),
        polarity=np.array([m["polarity"] for m in kernel_meta], dtype=np.int8),
    )
    summary = {
        "n_kernels": int(len(kernels)),
        "shape": list(kernel_stack.shape[1:]),
        "mean_istft_stft_energy_retention": float(np.mean(recon_ratios)),
        "min_istft_stft_energy_retention": float(np.min(recon_ratios)),
    }
    (OUT / "kernel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
