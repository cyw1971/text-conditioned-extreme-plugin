"""Build data/grid-freq-16k from Zenodo 21461024 (frequency_london.csv, 50 Hz GB grid).

Bipolar real-world benchmark (sigma in {+1, -1}) with symmetric physical exceedance
threshold |Delta f| >= 0.150 Hz (150 mHz excursion from 50.00 Hz nominal), at 2-min
cadence (120s, L=128 = 4.27 hr), strict chronological non-overlapping splits:
    train: 16,000 windows
    val  :  1,500 windows
    test :  1,000 windows
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "src"), str(ROOT / "scripts" / "data")):
    if p not in sys.path:
        sys.path.insert(0, p)

from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag

RAW_CSV = ROOT / "data" / "raw" / "frequency_london.csv"
OUT = ROOT / "data" / "grid-freq-16k"
RAW_THRESHOLD = 0.150  # symmetric +/- 0.150 Hz excursion from 50.00 Hz
WIN_LEN = 128
MAX_EVENTS = 3


def annotate_freq_sample(seq: np.ndarray, thr: float = RAW_THRESHOLD) -> dict:
    t = np.arange(len(seq), dtype=np.float32)
    k = 17
    pad = k // 2
    padded = np.pad(seq, (pad, pad), mode="edge")
    win = np.hanning(k + 2)[1:-1]
    win = win / win.sum()
    b_gt = np.convolve(padded, win, mode="valid").astype(np.float32)
    r_gt = (seq - b_gt).astype(np.float32)

    slope = float(np.polyfit(t / len(seq), b_gt, 1)[0])
    if slope > 0.04:
        trend_txt = "rising baseline frequency"
    elif slope < -0.04:
        trend_txt = "falling baseline frequency"
    else:
        trend_txt = "steady baseline frequency"

    above = np.abs(seq) >= thr
    ev_valid = np.zeros(MAX_EVENTS, dtype=bool)
    ev_ts = np.zeros(MAX_EVENTS, dtype=np.int64)
    ev_te = np.zeros(MAX_EVENTS, dtype=np.int64)
    ev_topo = np.zeros(MAX_EVENTS, dtype=np.int64)
    ev_pol = np.zeros(MAX_EVENTS, dtype=np.int64)
    ev_amp = np.zeros(MAX_EVENTS, dtype=np.float32)
    ev_center = np.zeros(MAX_EVENTS, dtype=np.int64)

    segs = []
    i = 0
    n = len(seq)
    while i < n:
        if above[i]:
            pol = 1 if seq[i] >= 0 else -1
            j = i
            while j < n and above[j] and (1 if seq[j] >= 0 else -1) == pol:
                j += 1
            pk_abs = float(np.max(np.abs(seq[i:j])))
            segs.append((pk_abs, i, j - 1, pol))
            i = j
        else:
            i += 1
    segs.sort(key=lambda z: -z[0])
    segs = segs[:MAX_EVENTS]
    segs.sort(key=lambda z: z[1])

    ev_descs = []
    for k_idx, (pk_abs, ts, te, pol) in enumerate(segs):
        ev_valid[k_idx] = True
        ev_ts[k_idx] = ts
        ev_te[k_idx] = max(te, ts + 1)
        sub_seg = seq[ts : te + 1]
        c = int(ts + (np.argmax(sub_seg) if pol > 0 else np.argmin(sub_seg)))
        ev_center[k_idx] = c
        ev_amp[k_idx] = float(pol * (seq[c] - b_gt[c]))
        ev_pol[k_idx] = pol
        dur = te - ts + 1
        ev_topo[k_idx] = 1 if dur <= 4 else (2 if (c - ts) < (te - c) else (3 if dur >= 10 else 4))
        pos = "early" if c < 43 else ("middle" if c < 85 else "late")
        sev = "severe" if pk_abs >= thr * 1.25 else "high"
        pol_txt = "positive over-frequency spike" if pol > 0 else "negative under-frequency drop"
        shape = "sharp" if dur <= 4 else ("sustained" if dur >= 10 else "transient")
        ev_descs.append(f"a {sev} {shape} {pol_txt} in the {pos} period")

    if ev_descs:
        cap = f"Power grid frequency deviation with {trend_txt}, featuring " + " and ".join(ev_descs) + "."
    else:
        cap = f"Power grid frequency deviation with {trend_txt} and normal fluctuations within operational bounds."

    seg_reg = np.zeros(3, dtype=np.int64)
    for s in range(3):
        lo, hi = s * 42, (s + 1) * 42 if s < 2 else len(seq)
        mx = float(np.max(np.abs(seq[lo:hi])))
        if mx >= thr:
            seg_reg[s] = 2
        elif mx >= thr * 0.65:
            seg_reg[s] = 1
        else:
            seg_reg[s] = 0

    return {
        "b_gt": b_gt,
        "r_gt": r_gt,
        "ev_valid": ev_valid,
        "ev_ts": ev_ts,
        "ev_te": ev_te,
        "ev_topo": ev_topo,
        "ev_pol": ev_pol,
        "ev_amp": ev_amp,
        "ev_center": ev_center,
        "seg_reg": seg_reg,
        "is_extreme": int(above.any()),
        "caption": cap,
    }


def extract_windows(series: np.ndarray, stride: int, max_n: int, rng: np.random.Generator, target_ext_rate: float = 0.60) -> np.ndarray:
    idx_all = list(range(0, len(series) - WIN_LEN + 1, stride))
    ext_idx = [i for i in idx_all if float(np.max(np.abs(series[i : i + WIN_LEN]))) >= RAW_THRESHOLD]
    non_idx = [i for i in idx_all if float(np.max(np.abs(series[i : i + WIN_LEN]))) < RAW_THRESHOLD]
    rng.shuffle(ext_idx)
    rng.shuffle(non_idx)
    n_ext = min(len(ext_idx), int(round(max_n * target_ext_rate)))
    n_non = min(len(non_idx), max_n - n_ext)
    chosen = ext_idx[:n_ext] + non_idx[:n_non]
    if len(chosen) < max_n:
        rest = ext_idx[n_ext:] + non_idx[n_non:]
        rng.shuffle(rest)
        chosen += rest[: max_n - len(chosen)]
    rng.shuffle(chosen)
    return np.stack([series[i : i + WIN_LEN] for i in chosen], axis=0).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading frequency_london.csv (2-min sampling, dt=120s)...", flush=True)
    vals = []
    with open(RAW_CSV, "r", encoding="utf-8", errors="ignore") as f:
        f.readline()
        for idx, line in enumerate(f):
            if idx % 120 != 0:
                continue
            parts = line.strip().split(",")
            if len(parts) == 2:
                try:
                    v = float(parts[1])
                    if 48.0 < v < 52.0:
                        vals.append(v - 50.0)
                except ValueError:
                    pass
    s120 = np.asarray(vals, dtype=np.float32)
    print(f"Resampled 2-min length: {len(s120):,} | min={s120.min():.4f} max={s120.max():.4f} std={s120.std():.4f}", flush=True)

    # Strict chronological split
    n = len(s120)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.85)
    rng = np.random.default_rng(0)

    tr_raw = extract_windows(s120[:n_tr], stride=6, max_n=16000, rng=rng, target_ext_rate=0.60)
    va_raw = extract_windows(s120[n_tr:n_va], stride=10, max_n=1500, rng=rng, target_ext_rate=0.60)
    te_raw = extract_windows(s120[n_va:], stride=10, max_n=1000, rng=rng, target_ext_rate=0.60)

    # Empirical Assumption 3.1 check on test_raw extreme windows
    ext_m = np.max(np.abs(te_raw), axis=1) >= RAW_THRESHOLD
    win = make_hann(torch.device("cpu"))
    S = stft_1d(torch.from_numpy(te_raw[ext_m]), win)
    S_lo = torch.complex(torch.cat([S[:, :2].real, torch.zeros_like(S[:, 2:].real)], 1), zero_edge_imag(torch.cat([S[:, :2].imag, torch.zeros_like(S[:, 2:].imag)], 1)))
    S_hi = torch.complex(torch.cat([torch.zeros_like(S[:, :2].real), S[:, 2:].real], 1), zero_edge_imag(torch.cat([torch.zeros_like(S[:, :2].imag), S[:, 2:].imag], 1)))
    x_lo = istft_1d(S_lo, win).numpy()
    x_hi = istft_1d(S_hi, win).numpy()
    hi_share = float(np.mean(np.max(np.abs(x_hi), axis=1) / np.maximum(np.max(np.abs(te_raw[ext_m]), axis=1), 1e-6)))
    drop_below = float(np.mean(np.max(np.abs(x_lo), axis=1) < RAW_THRESHOLD))
    flat_all = float(np.mean(np.min(np.abs(te_raw[ext_m]), axis=1) >= RAW_THRESHOLD))
    print(f"Assumption 3.1 check (test extreme): f>=2_share={hi_share:.3f}, drop_below={drop_below:.3f}, flat_all={flat_all:.3f}", flush=True)

    mu = float(tr_raw.mean())
    sd = float(tr_raw.std()) + 1e-6

    meta_info = {
        "name": "Grid-Freq-16k",
        "source": "Zenodo 21461024 (frequency_london.csv, 50 Hz GB power grid frequency deviation, 2-min cadence)",
        "bipolar": True,
        "mu": mu,
        "sd": sd,
        "raw_threshold": RAW_THRESHOLD,
        "seq_len": WIN_LEN,
        "assumption_3_1": {"f>=2_peak_share": hi_share, "drop_below_wo_f>=2": drop_below, "flat_all_above": flat_all},
        "splits": {},
    }

    for sp, raw_arr in (("train", tr_raw), ("val", va_raw), ("test", te_raw)):
        norm_arr = ((raw_arr - mu) / sd).astype(np.float32)
        anns = [annotate_freq_sample(w, RAW_THRESHOLD) for w in raw_arr]
        b_norm = np.stack([(a["b_gt"] - mu) / sd for a in anns], axis=0).astype(np.float32)
        r_norm = np.stack([a["r_gt"] / sd for a in anns], axis=0).astype(np.float32)
        caps = np.array([a["caption"] for a in anns], dtype=object)
        ev_valid = np.stack([a["ev_valid"] for a in anns], axis=0)
        ev_ts = np.stack([a["ev_ts"] for a in anns], axis=0)
        ev_te = np.stack([a["ev_te"] for a in anns], axis=0)
        ev_topo = np.stack([a["ev_topo"] for a in anns], axis=0)
        ev_pol = np.stack([a["ev_pol"] for a in anns], axis=0)
        ev_amp = np.stack([a["ev_amp"] / sd for a in anns], axis=0).astype(np.float32)
        ev_center = np.stack([a["ev_center"] for a in anns], axis=0)
        seg_reg = np.stack([a["seg_reg"] for a in anns], axis=0)
        ext_rate = float(np.mean([a["is_extreme"] for a in anns]))
        pos_ev = int((ev_pol[ev_valid] > 0).sum())
        neg_ev = int((ev_pol[ev_valid] < 0).sum())

        np.save(OUT / f"{sp}_ts.npy", norm_arr[:, :, None])
        np.save(OUT / f"{sp}_text_caps.npy", caps)
        np.savez(
            OUT / f"{sp}_meta_gt.npz",
            raw_ts=raw_arr,
            b_gt=b_norm,
            r_gt=r_norm,
            ev_valid=ev_valid,
            ev_ts=ev_ts,
            ev_te=ev_te,
            ev_topology=ev_topo,
            ev_polarity=ev_pol,
            ev_prominence=ev_amp,
            ev_center=ev_center,
            seg_regime=seg_reg,
        )
        meta_info["splits"][sp] = {"n": int(len(raw_arr)), "extreme_rate": ext_rate, "pos_events": pos_ev, "neg_events": neg_ev}
        print(f"  [{sp:5s}] n={len(raw_arr):5d} ext_rate={ext_rate:.3f} pos_ev={pos_ev} neg_ev={neg_ev}", flush=True)

    (OUT / "meta.json").write_text(json.dumps(meta_info, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
