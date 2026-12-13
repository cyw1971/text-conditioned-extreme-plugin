"""Offline Unit-Prominence Local STFT Kernel Extractor for Synth-EX.

Extracts center-aligned, mid/high-frequency (f >= 2) complex STFT kernels of shape
(n_freq_ev, W_loc) = (15, 9) from Synth-EX training residuals, normalized to unit
time-domain peak amplitude max|ISTFT(P_hat)| = 1.

Supports two kernel construction methods via `--method`:
  - `kshape` (default): SBD shift-invariant time-domain clustering -> single STFT,
    eliminating sub-frame phase cancellation.
  - `stft_kmeans` (legacy): direct Euclidean K-Means in complex STFT space.

Also verifies ISTFT round-trip energy preservation (no overlap-add cancellation).
"""

from __future__ import annotations

import argparse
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
HALF_T = 16
PATCH_LEN = 2 * HALF_T + 1  # 33 time-domain samples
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


def _sbd_align_batch(X: np.ndarray, center: np.ndarray, max_shift: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Find best integer shift in [-max_shift, max_shift] maximizing cosine similarity with center."""
    n = X.shape[0]
    c_norm = center / (np.linalg.norm(center) + 1e-8)
    best_sim = np.full(n, -1e9, dtype=np.float64)
    best_aligned = np.zeros_like(X)
    for s in range(-max_shift, max_shift + 1):
        shifted = np.zeros_like(X)
        if s > 0:
            shifted[:, s:] = X[:, :-s]
        elif s < 0:
            shifted[:, :s] = X[:, -s:]
        else:
            shifted[:] = X
        x_norms = np.linalg.norm(shifted, axis=1) + 1e-8
        sim = (shifted @ c_norm) / x_norms
        better = sim > best_sim
        best_sim[better] = sim[better]
        best_aligned[better] = shifted[better]
    return best_sim, best_aligned


def kshape_numpy(X: np.ndarray, k: int, n_iter: int = 25, max_shift: int = 4, seed: int = 0) -> np.ndarray:
    """Shift-invariant time-domain clustering (SBD) returning K unit-peak barycenters."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=k, replace=False)
    centers = X[idx].copy()
    for _ in range(n_iter):
        sims = np.zeros((X.shape[0], k), dtype=np.float64)
        aligned_all = np.zeros((k, X.shape[0], X.shape[1]), dtype=np.float32)
        for c in range(k):
            s_c, al_c = _sbd_align_batch(X, centers[c], max_shift=max_shift)
            sims[:, c] = s_c
            aligned_all[c] = al_c
        labels = np.argmax(sims, axis=1)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                grp = aligned_all[c, mask]
                grp_u = grp / (np.linalg.norm(grp, axis=1, keepdims=True) + 1e-8)
                cent = grp_u.mean(axis=0)
                pk = float(np.max(np.abs(cent)))
                if pk > 1e-6:
                    centers[c] = cent / pk
    return centers


def time_patch_to_stft_15x9(patch_t: np.ndarray) -> np.ndarray:
    """Place a 33-sample time-domain barycenter at c_mid=64 (frame 16) and take STFT[2:, 12:21]."""
    sig = np.zeros(LENGTH, dtype=np.float32)
    c_mid = 16 * HOP
    sig[c_mid - HALF_T : c_mid + HALF_T + 1] = patch_t.astype(np.float32)
    Z = compute_stft(sig)
    return Z[2:, 16 - HALF_W : 16 + HALF_W + 1]


def extract_time_patch(r_unit: np.ndarray, c: int) -> np.ndarray:
    """Extract zero-padded 33-sample time patch centered at c."""
    patch = np.zeros(PATCH_LEN, dtype=np.float32)
    lo = c - HALF_T
    hi = c + HALF_T + 1
    src_lo = max(0, lo)
    src_hi = min(LENGTH, hi)
    dst_lo = src_lo - lo
    dst_hi = dst_lo + (src_hi - src_lo)
    patch[dst_lo:dst_hi] = r_unit[src_lo:src_hi]
    return patch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build offline unit-prominence 15x9 STFT kernels.")
    parser.add_argument(
        "--method",
        type=str,
        default="kshape",
        choices=["kshape", "stft_kmeans"],
        help="Clustering method: 'kshape' (SBD time-domain -> STFT, default) or 'stft_kmeans' (legacy).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA,
        help="Dataset directory containing train_meta_gt.npz.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT,
        help="Output directory for unit_kernels_15x9.npz and kernel_summary.json.",
    )
    parser.add_argument("--max-shift", type=int, default=4, help="Max integer shift for k-Shape SBD alignment.")
    parser.add_argument("--n-iter", type=int, default=25, help="Number of clustering iterations.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for clustering initialization.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = np.load(args.data_dir / "train_meta_gt.npz")
    r_gt = meta["r_gt"]
    valid = meta["ev_valid"]
    topos = meta["ev_topology"]
    pols = meta["ev_polarity"]
    centers = meta["ev_center"]

    # Collect unit-normalized patches grouped by (topo, polarity)
    stft_buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    time_buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    for i in range(len(r_gt)):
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
            if args.method == "kshape":
                time_buckets.setdefault((topo, pol), []).append(extract_time_patch(r_unit, c))
            else:
                Z = compute_stft(r_unit)  # (17, 33)
                patch = Z[2:, tau_c - HALF_W : tau_c + HALF_W + 1]  # (15, 9) complex
                stft_buckets.setdefault((topo, pol), []).append(patch)

    kernels = []
    kernel_meta = []
    recon_ratios = []

    for topo in (TOPO_SHARP, TOPO_SKEWED, TOPO_DOUBLE, TOPO_PLATEAU):
        for pol in (1, -1):
            if args.method == "kshape":
                patches_t = time_buckets.get((topo, pol), [])
                if len(patches_t) < K_PER_TOPO:
                    continue
                arr_t = np.stack(patches_t[:600], axis=0)  # (M, 33)
                barycenters = kshape_numpy(
                    arr_t,
                    K_PER_TOPO,
                    n_iter=args.n_iter,
                    max_shift=args.max_shift,
                    seed=args.seed,
                )
                raw_kernels = [time_patch_to_stft_15x9(barycenters[k_idx]) for k_idx in range(K_PER_TOPO)]
            else:
                patches = stft_buckets.get((topo, pol), [])
                if len(patches) < K_PER_TOPO:
                    continue
                arr = np.stack(patches[:600], axis=0)  # (M, 15, 9)
                flat = np.concatenate([arr.real.reshape(len(arr), -1), arr.imag.reshape(len(arr), -1)], axis=1)
                centers_km = kmeans_numpy(flat, K_PER_TOPO, n_iter=args.n_iter, seed=args.seed)
                raw_kernels = []
                for k_idx in range(K_PER_TOPO):
                    c_vec = centers_km[k_idx]
                    half = c_vec.size // 2
                    raw_kernels.append(c_vec[:half].reshape(15, W_LOC) + 1j * c_vec[half:].reshape(15, W_LOC))

            for k_idx, P_c in enumerate(raw_kernels):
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
        out_dir / "unit_kernels_15x9.npz",
        kernels_real=kernel_stack.real,
        kernels_imag=kernel_stack.imag,
        topo=np.array([m["topo"] for m in kernel_meta], dtype=np.int8),
        polarity=np.array([m["polarity"] for m in kernel_meta], dtype=np.int8),
    )
    summary = {
        "method": args.method,
        "n_kernels": int(len(kernels)),
        "shape": list(kernel_stack.shape[1:]),
        "mean_istft_stft_energy_retention": float(np.mean(recon_ratios)),
        "min_istft_stft_energy_retention": float(np.min(recon_ratios)),
    }
    (out_dir / "kernel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
