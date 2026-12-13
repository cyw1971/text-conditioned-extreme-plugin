"""First-principles comparison of prototype dictionary methods on Synth-EX residuals:
  1) STFT-KMeans (current baseline: Euclidean K-Means directly in complex STFT space)
  2) k-Shape -> STFT (time-domain shift-invariant SBD alignment & barycenter, then STFT)
  3) Sparse-CDL -> STFT (time-domain convolutional dictionary learning, then STFT)

Evaluates P1 (sharpness / high-freq retention / round-trip consistency),
P2 (unseen val event reconstruction L1 & slope L1), and
P3 (controlled +/-2 sub-frame jitter phase-cancellation stress test).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plugin.stft_utils import HOP, LENGTH, N_FFT, N_FRAME, N_FREQ, istft_1d, make_hann, stft_1d
from synthex.generator import TOPO_DOUBLE, TOPO_PLATEAU, TOPO_SHARP, TOPO_SKEWED

DATA = ROOT / "data" / "synth-ex"
OUT = ROOT / "outputs" / "spectral_kernels"
WIN_T = 33  # local time window (~9 STFT frames) centered at event
HALF_T = WIN_T // 2
K_TOTAL = 16


def extract_time_patches(split: str, max_per_topo: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Extract unit-peak isolated time-domain event patches (N, 33) with hop-quantized centers."""
    meta = np.load(DATA / f"{split}_meta_gt.npz")
    r_gt = meta["r_gt"]
    valid = meta["ev_valid"]
    topos = meta["ev_topology"]
    centers = meta["ev_center"]

    patches, topo_ids = [], []
    counts = {t: 0 for t in (TOPO_SHARP, TOPO_SKEWED, TOPO_DOUBLE, TOPO_PLATEAU)}

    for i in range(len(r_gt)):
        for j in range(valid.shape[1]):
            if not valid[i, j]:
                continue
            tp = int(topos[i, j])
            if counts[tp] >= max_per_topo:
                continue
            c = int(centers[i, j])
            # Quantize to nearest STFT frame center (simulates hop=4 quantization!)
            tau_c = int(round(c / HOP))
            c_q = tau_c * HOP
            if c_q - HALF_T < 0 or c_q + HALF_T + 1 > LENGTH:
                continue
            seg = r_gt[i, c_q - HALF_T : c_q + HALF_T + 1].copy()
            pk = float(np.max(np.abs(seg)))
            if pk < 1e-4:
                continue
            patches.append((seg / pk).astype(np.float32))
            topo_ids.append(tp)
            counts[tp] += 1

    return np.stack(patches, axis=0), np.array(topo_ids, dtype=np.int64)


def patches_to_stft_15x9(wavs: np.ndarray) -> torch.Tensor:
    """Place (M, 33) time patches at center of 128-len canvas and extract (M, 15, 9) STFT."""
    canvas = torch.zeros((len(wavs), LENGTH), dtype=torch.float32)
    c_mid = 16 * HOP  # frame 16 -> sample 64
    canvas[:, c_mid - HALF_T : c_mid + HALF_T + 1] = torch.from_numpy(wavs)
    S = stft_1d(canvas, make_hann(torch.device("cpu")))
    return S[:, 2:, 16 - 4 : 16 + 5]  # (M, 15, 9) complex


def stft_15x9_to_time(P_c: torch.Tensor) -> torch.Tensor:
    """Invert (M, 15, 9) complex kernels placed at frame 16 back to (M, 33) time waveform."""
    M = P_c.shape[0]
    canvas = torch.zeros((M, N_FREQ, N_FRAME), dtype=torch.complex64)
    canvas[:, 2:, 16 - 4 : 16 + 5] = P_c
    wav = istft_1d(canvas, make_hann(torch.device("cpu")))
    c_mid = 16 * HOP
    return wav[:, c_mid - HALF_T : c_mid + HALF_T + 1]


def kmeans_np(X: np.ndarray, k: int, n_iter: int = 30, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), size=k, replace=False)].copy()
    for _ in range(n_iter):
        d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        lbl = np.argmin(d2, axis=1)
        for c in range(k):
            m = lbl == c
            if np.any(m):
                centers[c] = X[m].mean(axis=0)
    return centers


# --- Method 1: STFT-KMeans (baseline) ---
def fit_stft_kmeans(wavs: np.ndarray, k: int = K_TOTAL) -> torch.Tensor:
    S_p = patches_to_stft_15x9(wavs)  # (N, 15, 9)
    flat = torch.cat([S_p.real.reshape(len(wavs), -1), S_p.imag.reshape(len(wavs), -1)], dim=1).numpy()
    centers = kmeans_np(flat, k=k, n_iter=30, seed=0)
    half = centers.shape[1] // 2
    P_c = torch.complex(
        torch.from_numpy(centers[:, :half].reshape(k, 15, 9).astype(np.float32)),
        torch.from_numpy(centers[:, half:].reshape(k, 15, 9).astype(np.float32)),
    )
    # Normalize each to unit time-domain peak
    t_wav = stft_15x9_to_time(P_c)
    pks = t_wav.abs().amax(dim=1).clamp_min(1e-6).view(k, 1, 1)
    return P_c / pks


# --- Method 2: k-Shape (SBD shift-invariant time-domain clustering -> single STFT) ---
def _sbd_align_batch(X: np.ndarray, center: np.ndarray, max_shift: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Find best shift in [-max_shift, max_shift] maximizing dot-product with center."""
    N, L = X.shape
    c_norm = center / (np.linalg.norm(center) + 1e-8)
    best_sim = np.full(N, -1e9, dtype=np.float64)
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


def fit_kshape_stft(wavs: np.ndarray, k: int = K_TOTAL, n_iter: int = 20, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    centers = wavs[rng.choice(len(wavs), size=k, replace=False)].copy()
    for _ in range(n_iter):
        sims = np.zeros((len(wavs), k), dtype=np.float64)
        aligned_all = np.zeros((k, len(wavs), wavs.shape[1]), dtype=np.float32)
        for c in range(k):
            s_c, al_c = _sbd_align_batch(wavs, centers[c], max_shift=4)
            sims[:, c] = s_c
            aligned_all[c] = al_c
        lbl = np.argmax(sims, axis=1)
        for c in range(k):
            m = lbl == c
            if np.any(m):
                # Barycenter: leading eigenvector / mean of unit-norm aligned curves
                grp = aligned_all[c, m]
                grp_u = grp / (np.linalg.norm(grp, axis=1, keepdims=True) + 1e-8)
                cent = grp_u.mean(axis=0)
                pk = np.max(np.abs(cent))
                if pk > 1e-6:
                    centers[c] = cent / pk
    P_c = patches_to_stft_15x9(centers.astype(np.float32))
    t_wav = stft_15x9_to_time(P_c)
    pks = t_wav.abs().amax(dim=1).clamp_min(1e-6).view(k, 1, 1)
    return P_c / pks


# --- Method 3: Sparse Convolutional Dictionary Learning (CDL -> STFT) ---
def fit_cdl_stft(wavs: np.ndarray, k: int = K_TOTAL, n_steps: int = 250, seed: int = 0) -> torch.Tensor:
    """Learn K unit-norm time-domain shiftable atoms via sparse ISTA + Adam dictionary update."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.from_numpy(wavs).to(device).unsqueeze(1)  # (N, 1, 33)
    # Initialize atoms from k random unit patches
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(len(wavs), size=k, replace=False)
    D = nn.Parameter(torch.from_numpy(wavs[init_idx]).to(device).unsqueeze(1))  # (K, 1, 33)
    opt = torch.optim.Adam([D], lr=0.02)

    for _ in range(n_steps):
        idx = torch.randint(0, len(wavs), (256,), device=device)
        xb = X[idx]  # (B, 1, 33)
        # Fast shift-invariant sparse coding (3-step ISTA over shifts in [-6, 6])
        with torch.no_grad():
            D_n = D / D.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            z = torch.zeros((256, k, 13), device=device)  # shifts -6..+6
            for _ in range(5):
                rec = F.conv_transpose1d(z, D_n, padding=6)  # (B, 1, 33)
                # Wait: D_n is (K, 1, 33), z is (B, K, 13) -> conv_transpose1d gives 13 + 33 - 1 - 2*pad
                # To get output length 33: 13 + 33 - 1 - 2*p = 33 => 2*p = 12 => p = 6! Exact!
                grad = F.conv1d(rec - xb, D_n, padding=6)
                z = z - 0.3 * grad
                # Soft-thresholding for sparsity
                z = torch.sign(z) * F.relu(z.abs() - 0.12)
        D_n = D / D.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rec = F.conv_transpose1d(z, D_n, padding=6)
        loss = F.mse_loss(rec, xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        atoms = D.squeeze(1).cpu().numpy().astype(np.float32)
        pks = np.max(np.abs(atoms), axis=1, keepdims=True).clip(1e-6, None)
        atoms = atoms / pks
    P_c = patches_to_stft_15x9(atoms)
    t_wav = stft_15x9_to_time(P_c)
    pks = t_wav.abs().amax(dim=1).clamp_min(1e-6).view(k, 1, 1)
    return P_c / pks


# --- Diagnostics P1, P2, P3 ---
def eval_p1_sharpness(P_c: torch.Tensor, ref_wavs: np.ndarray) -> dict[str, float]:
    # Reference real single-sample stats
    S_ref = patches_to_stft_15x9(ref_wavs)
    ref_pow = S_ref.abs() ** 2
    ref_hf_ratio = float((ref_pow[:, 4:, :].sum(dim=(1, 2)) / ref_pow.sum(dim=(1, 2)).clamp_min(1e-8)).mean())
    ref_slope = float(np.mean(np.max(np.abs(np.diff(ref_wavs, axis=1)), axis=1)))

    # Dictionary stats after ISTFT
    wavs_d = stft_15x9_to_time(P_c).numpy()
    S_rt = patches_to_stft_15x9(wavs_d)
    rt_ret = float((S_rt.abs().flatten(1).norm(dim=1) / P_c.abs().flatten(1).norm(dim=1).clamp_min(1e-8)).mean())

    pow_d = S_rt.abs() ** 2
    hf_ratio = float((pow_d[:, 4:, :].sum(dim=(1, 2)) / pow_d.sum(dim=(1, 2)).clamp_min(1e-8)).mean())
    slope = float(np.mean(np.max(np.abs(np.diff(wavs_d, axis=1)), axis=1)))

    return {
        "hf_energy_ratio_vs_ref": hf_ratio / ref_hf_ratio,
        "max_slope_vs_ref": slope / ref_slope,
        "istft_roundtrip_retention": rt_ret,
    }


def eval_p2_reconstruction(P_c: torch.Tensor, val_wavs: np.ndarray, val_topos: np.ndarray) -> dict[str, float]:
    """Test Top-1 best-shift & Top-3 sparse combination on unseen val residuals."""
    atoms = stft_15x9_to_time(P_c).numpy()  # (K, 33)
    X = val_wavs  # (N, 33)

    # Top-1 shift-invariant match
    best_l1 = np.full(len(X), 1e9, dtype=np.float64)
    best_slope = np.full(len(X), 1e9, dtype=np.float64)
    for k in range(len(atoms)):
        a = atoms[k]
        for s in range(-4, 5):
            sh = np.zeros_like(a)
            if s > 0:
                sh[s:] = a[:-s]
            elif s < 0:
                sh[:s] = a[-s:]
            else:
                sh[:] = a
            denom = float(np.dot(sh, sh)) + 1e-8
            alpha = (X @ sh) / denom  # (N,)
            rec = alpha[:, None] * sh[None, :]
            l1 = np.mean(np.abs(X - rec), axis=1)
            sl = np.mean(np.abs(np.diff(X, axis=1) - np.diff(rec, axis=1)), axis=1)
            better = l1 < best_l1
            best_l1[better] = l1[better]
            best_slope[better] = sl[better]

    # Top-3 sparse shift-invariant combination via simple OMP over (K * 9 shifts)
    bank = []
    for k in range(len(atoms)):
        a = atoms[k]
        for s in range(-4, 5):
            sh = np.zeros_like(a)
            if s > 0:
                sh[s:] = a[:-s]
            elif s < 0:
                sh[:s] = a[-s:]
            else:
                sh[:] = a
            nrm = np.linalg.norm(sh)
            if nrm > 1e-6:
                bank.append(sh / nrm)
    B = np.stack(bank, axis=0)  # (M, 33)

    omp_l1, omp_slope = [], []
    for i in range(len(X)):
        y = X[i]
        res = y.copy()
        chosen = []
        for _ in range(3):
            dots = np.abs(B @ res)
            idx = int(np.argmax(dots))
            if idx not in chosen:
                chosen.append(idx)
            Sub = B[chosen].T  # (33, r)
            coef, _, _, _ = np.linalg.lstsq(Sub, y, rcond=None)
            res = y - Sub @ coef
        rec = y - res
        omp_l1.append(float(np.mean(np.abs(res))))
        omp_slope.append(float(np.mean(np.abs(np.diff(y) - np.diff(rec)))))

    dbl_m = val_topos == TOPO_DOUBLE
    return {
        "top1_l1": float(best_l1.mean()),
        "top1_slope_l1": float(best_slope.mean()),
        "top1_double_l1": float(best_l1[dbl_m].mean()),
        "top3_omp_l1": float(np.mean(omp_l1)),
        "top3_omp_slope_l1": float(np.mean(omp_slope)),
        "top3_omp_double_l1": float(np.mean(np.array(omp_l1)[dbl_m])),
    }


def eval_p3_jitter_stress(train_wavs: np.ndarray, train_topos: np.ndarray) -> dict[str, float]:
    """Take sharp impulses with +/-2 sample jitter, compare STFT-KMeans vs k-Shape peak retention."""
    sharp = train_wavs[train_topos == TOPO_SHARP][:200]
    P_km = fit_stft_kmeans(sharp, k=1)
    P_ks = fit_kshape_stft(sharp, k=1)
    # Note: both are normalized at the end, so measure PRE-normalization raw mean retention:
    S_p = patches_to_stft_15x9(sharp)
    raw_stft_mean = S_p.mean(dim=0, keepdim=True)
    raw_km_peak = float(stft_15x9_to_time(raw_stft_mean).abs().max())

    # k-Shape aligned mean before normalization
    _, aligned = _sbd_align_batch(sharp, sharp[0], max_shift=4)
    raw_ks_peak = float(np.max(np.abs(aligned.mean(axis=0))))

    return {
        "sharp_jitter_raw_peak_stft_kmeans": raw_km_peak,
        "sharp_jitter_raw_peak_kshape": raw_ks_peak,
        "peak_retention_gain_ratio": raw_ks_peak / max(raw_km_peak, 1e-6),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr_wavs, tr_topos = extract_time_patches("train", max_per_topo=300)
    va_wavs, va_topos = extract_time_patches("val", max_per_topo=100)
    print(f"Loaded train={tr_wavs.shape}, val={va_wavs.shape}", flush=True)

    P_km = fit_stft_kmeans(tr_wavs, k=K_TOTAL)
    P_ks = fit_kshape_stft(tr_wavs, k=K_TOTAL)
    P_cdl = fit_cdl_stft(tr_wavs, k=K_TOTAL)

    results = {
        "P1_sharpness": {
            "stft_kmeans": eval_p1_sharpness(P_km, tr_wavs),
            "kshape_stft": eval_p1_sharpness(P_ks, tr_wavs),
            "cdl_stft": eval_p1_sharpness(P_cdl, tr_wavs),
        },
        "P2_val_reconstruction": {
            "stft_kmeans": eval_p2_reconstruction(P_km, va_wavs, va_topos),
            "kshape_stft": eval_p2_reconstruction(P_ks, va_wavs, va_topos),
            "cdl_stft": eval_p2_reconstruction(P_cdl, va_wavs, va_topos),
        },
        "P3_jitter_stress": eval_p3_jitter_stress(tr_wavs, tr_topos),
    }
    (OUT / "first_principles_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
