"""Attribute Separation Analysis on Synth-EX (inspired by TextPlot Sec 4.6).

Measures incremental R^2 overlap O(a, b) between background attributes
(trend direction, seasonal cycle) and local segment events (beg, mid, end)
across: Raw 1D time series vs Global FFT vs STFT (n_fft=32, hop=4).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import stft as scipy_stft

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synth-ex"
OUT = ROOT / "outputs" / "synthex_diag"


def design_matrix(meta: dict) -> dict[str, np.ndarray]:
    n = meta["dir_id"].shape[0]
    # Direction: 0/1 -> 1 col
    d_col = meta["dir_id"][:, None].astype(np.float64)
    # Cycles: one-hot 0,1,2,3 -> 3 cols
    cyc = meta["cycles"]
    c_cols = np.column_stack([(cyc == k).astype(np.float64) for k in (1, 2, 3)])
    # Local event presence at seg 0, 1, 2
    ev_segs = []
    for seg in (0, 1, 2):
        has = np.any(meta["ev_valid"] & (meta["ev_segment"] == seg), axis=1).astype(np.float64)
        ev_segs.append(has[:, None])
    return {
        "direction": d_col,
        "season": c_cols,
        "ev_beg": ev_segs[0],
        "ev_mid": ev_segs[1],
        "ev_end": ev_segs[2],
    }


def _r2_ols(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """R^2 per target column in Y (N, M) from design X (N, P)."""
    Xa = np.column_stack([np.ones(X.shape[0]), X])
    beta, _, _, _ = np.linalg.lstsq(Xa, Y, rcond=None)
    pred = Xa @ beta
    ss_res = np.sum((Y - pred) ** 2, axis=0)
    ss_tot = np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    return 1.0 - ss_res / ss_tot


def attribute_distributions(Y: np.ndarray, blocks: dict[str, np.ndarray], n_perm: int = 20, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    names = list(blocks.keys())
    X_full = np.hstack([blocks[k] for k in names])
    r2_full = _r2_ols(X_full, Y)

    dists: dict[str, np.ndarray] = {}
    for name in names:
        others = [blocks[k] for k in names if k != name]
        X_red = np.hstack(others)
        s = r2_full - _r2_ols(X_red, Y)

        # Permutation baseline
        perm_scores = np.zeros((n_perm, Y.shape[1]), dtype=np.float64)
        blk = blocks[name]
        for p in range(n_perm):
            idx = rng.permutation(Y.shape[0])
            X_perm = np.hstack([blk[idx] if k == name else blocks[k] for k in names])
            perm_scores[p] = _r2_ols(X_perm, Y) - r2_full + s  # approx; exact perm R2 diff:
            # More exact: r2_full_perm - r2_red
            perm_scores[p] = _r2_ols(X_perm, Y) - _r2_ols(X_red, Y)

        q = np.maximum(s - perm_scores.mean(axis=0), 0.0)
        tot = q.sum()
        dists[name] = q / tot if tot > 1e-12 else np.ones_like(q) / len(q)
    return dists


def overlap(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(np.minimum(p, q)))


def summarize(dists: dict[str, np.ndarray]) -> dict[str, float]:
    bg_ev = np.mean([overlap(dists[b], dists[e]) for b in ("direction", "season") for e in ("ev_beg", "ev_mid", "ev_end")])
    ev_ev = np.mean([overlap(dists[a], dists[b]) for a, b in (("ev_beg", "ev_mid"), ("ev_beg", "ev_end"), ("ev_mid", "ev_end"))])
    all_pairs = []
    keys = list(dists.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            all_pairs.append(overlap(dists[keys[i]], dists[keys[j]]))
    return {"bg_vs_local": float(bg_ev), "local_vs_local": float(ev_ev), "all_avg": float(np.mean(all_pairs))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x = np.load(DATA / "train_ts.npy")[:5000, :, 0]
    meta_raw = np.load(DATA / "train_meta_gt.npz")
    meta = {k: meta_raw[k][:5000] for k in meta_raw.files}
    blocks = design_matrix(meta)

    # 1. Raw 1D
    d_raw = attribute_distributions(x.astype(np.float64), blocks)
    res_raw = summarize(d_raw)

    # 2. Global FFT power
    fft_pow = np.abs(np.fft.rfft(x, axis=1)) ** 2
    d_fft = attribute_distributions(fft_pow.astype(np.float64), blocks)
    res_fft = summarize(d_fft)

    # 3. STFT (n_fft=32, hop=4) power
    _, _, Zxx = scipy_stft(
        x.astype(np.float32),
        nperseg=32,
        noverlap=28,
        nfft=32,
        window="hann",
        boundary="zeros",
        padded=True,
        axis=1,
    )
    stft_pow = (np.abs(Zxx) ** 2).reshape(x.shape[0], -1).astype(np.float64)
    d_stft = attribute_distributions(stft_pow, blocks)
    res_stft = summarize(d_stft)

    out = {"raw_1d": res_raw, "global_fft": res_fft, "stft_32_4": res_stft}
    (OUT / "stft_separation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
