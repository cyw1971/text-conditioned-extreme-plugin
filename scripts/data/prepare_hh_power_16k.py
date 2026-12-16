"""Build data/hh-power-16k from UCI Individual Household Electric Power Consumption (Global_active_power).

Uses E4GEN's exact extreme threshold (2.4905 kW, top ~10% of 10-min power) and strict chronological
non-overlapping splits:
    train: 16,000 windows (L=128, 10-min cadence)
    val  :  1,500 windows
    test :  1,000 windows
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "src"), str(ROOT / "scripts" / "data")):
    if p not in sys.path:
        sys.path.insert(0, p)

RAW_TXT = Path(r"d:\极值增强文本生成插件\_archives\hh_power\household_power_consumption.txt")
OUT = ROOT / "data" / "hh-power-16k"
RAW_THRESHOLD = 2.4905  # E4GEN exact top-10% extreme threshold (kW)
WIN_LEN = 128
MAX_EVENTS = 3


def annotate_power_sample(seq: np.ndarray, thr: float = RAW_THRESHOLD) -> dict:
    """Compute baseline b_gt, residual r_gt, event intervals, and concise domain caption."""
    t = np.arange(len(seq), dtype=np.float32)
    # Smooth low-frequency baseline (Gaussian-like moving average)
    k = 17
    pad = k // 2
    padded = np.pad(seq, (pad, pad), mode="edge")
    win = np.hanning(k + 2)[1:-1]
    win = win / win.sum()
    b_gt = np.convolve(padded, win, mode="valid").astype(np.float32)
    r_gt = (seq - b_gt).astype(np.float32)

    # Trend descriptor
    slope = float(np.polyfit(t / len(seq), b_gt, 1)[0])
    if slope > 0.35:
        trend_txt = "rising baseline demand"
    elif slope < -0.35:
        trend_txt = "falling baseline demand"
    else:
        trend_txt = "steady baseline demand"

    # Find extreme intervals above threshold
    above = seq >= thr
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
            j = i
            while j < n and above[j]:
                j += 1
            segs.append((float(seq[i:j].max()), i, j - 1))
            i = j
        else:
            i += 1
    segs.sort(key=lambda z: -z[0])
    segs = segs[:MAX_EVENTS]
    segs.sort(key=lambda z: z[1])

    ev_descs = []
    for k_idx, (pk, ts, te) in enumerate(segs):
        ev_valid[k_idx] = True
        ev_ts[k_idx] = ts
        ev_te[k_idx] = max(te, ts + 1)
        c = int(ts + np.argmax(seq[ts : te + 1]))
        ev_center[k_idx] = c
        ev_amp[k_idx] = float(pk - b_gt[c])
        ev_pol[k_idx] = 1
        dur = te - ts + 1
        # Simple morphology label for AttrEval compatibility
        ev_topo[k_idx] = 1 if dur <= 4 else (2 if (c - ts) < (te - c) else (3 if dur >= 10 else 4))
        pos = "early" if c < 43 else ("middle" if c < 85 else "late")
        sev = "severe" if pk >= thr * 1.4 else "high"
        shape = "sharp spike" if dur <= 4 else ("sustained surge" if dur >= 10 else "power peak")
        ev_descs.append(f"a {sev} {shape} in the {pos} period")

    if ev_descs:
        cap = f"Household electricity power consumption with {trend_txt}, featuring " + " and ".join(ev_descs) + "."
    else:
        cap = f"Household electricity power consumption with {trend_txt} and normal usage below extreme threshold."

    # 3-segment regime (0=none, 1=sub, 2=extreme) for AttrEval
    seg_reg = np.zeros(3, dtype=np.int64)
    for s in range(3):
        lo, hi = s * 42, (s + 1) * 42 if s < 2 else len(seq)
        mx = float(seq[lo:hi].max())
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
    ext_idx = [i for i in idx_all if float(series[i : i + WIN_LEN].max()) >= RAW_THRESHOLD]
    non_idx = [i for i in idx_all if float(series[i : i + WIN_LEN].max()) < RAW_THRESHOLD]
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
    print("Loading UCI HH-POWER...", flush=True)
    df = pd.read_csv(
        RAW_TXT,
        sep=";",
        usecols=["Date", "Time", "Global_active_power"],
        na_values=["?"],
        low_memory=False,
    )
    df["dt"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df["Global_active_power"] = pd.to_numeric(df["Global_active_power"], errors="coerce")
    s10 = df.set_index("dt")["Global_active_power"].resample("10min").mean().interpolate(limit_direction="both").to_numpy(dtype=np.float32)
    print(f"Resampled 10-min length: {len(s10):,} | min={s10.min():.3f} max={s10.max():.3f} mean={s10.mean():.3f}", flush=True)

    # Strict chronological split (zero overlap)
    n = len(s10)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.85)
    rng = np.random.default_rng(0)

    tr_raw = extract_windows(s10[:n_tr], stride=5, max_n=16000, rng=rng, target_ext_rate=0.60)
    va_raw = extract_windows(s10[n_tr:n_va], stride=8, max_n=1500, rng=rng, target_ext_rate=0.60)
    te_raw = extract_windows(s10[n_va:], stride=8, max_n=1000, rng=rng, target_ext_rate=0.60)

    mu = float(tr_raw.mean())
    sd = float(tr_raw.std()) + 1e-6

    meta_info = {
        "name": "HH-POWER-16k",
        "source": "UCI Individual Household Electric Power Consumption (Global_active_power, 10-min mean)",
        "mu": mu,
        "sd": sd,
        "raw_threshold": RAW_THRESHOLD,
        "seq_len": WIN_LEN,
        "splits": {},
    }

    for sp, raw_arr in (("train", tr_raw), ("val", va_raw), ("test", te_raw)):
        norm_arr = ((raw_arr - mu) / sd).astype(np.float32)
        anns = [annotate_power_sample(w, RAW_THRESHOLD) for w in raw_arr]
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

        np.save(OUT / f"{sp}_ts.npy", norm_arr[:, :, None])
        np.save(OUT / f"{sp}_text_caps.npy", caps)
        np.savez_compressed(
            OUT / f"{sp}_meta_gt.npz",
            raw_ts=raw_arr,
            b_gt=b_norm,
            r_gt=r_norm,
            ev_valid=ev_valid,
            ev_ts=ev_ts,
            ev_te=ev_te,
            ev_topo=ev_topo,
            ev_pol=ev_pol,
            ev_amp=ev_amp,
            ev_center=ev_center,
            seg_reg=seg_reg,
            ev_regime=np.array([int(r.max()) for r in seg_reg], dtype=np.int64),
        )
        meta_info["splits"][sp] = {"n": int(len(raw_arr)), "extreme_rate": ext_rate}
        print(f"  [{sp:5s}] n={len(raw_arr):5d} | extreme_rate={ext_rate*100:.1f}%", flush=True)

    (OUT / "meta.json").write_text(json.dumps(meta_info, indent=2), encoding="utf-8")
    print(f"Saved HH-POWER-16k -> {OUT} (mu={mu:.4f}, sd={sd:.4f}, thr={RAW_THRESHOLD})", flush=True)


if __name__ == "__main__":
    main()
