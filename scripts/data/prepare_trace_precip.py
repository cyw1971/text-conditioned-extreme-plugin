"""Filter & prepare TRACE retrieval dataset (ch=1 precipitation, L=168 -> 128) for VerbalTS + V3.1."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from synthex.generator import LENGTH, TOPO_DOUBLE, TOPO_PLATEAU, TOPO_SHARP, TOPO_SKEWED

TRACE_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\datasets\TRACE\preprocessed\dataset\retrieval")
OUT_DIR = ROOT / "data" / "trace-precip"
RAW_THR = 2.0  # mm/hr significant precipitation threshold (~93rd percentile)
RAW_SEV = 8.0  # mm/hr severe storm threshold
MAX_EVENTS = 3

SEG_PHRASES = {0: "at the beginning", 1: "in the middle", 2: "at the end"}


def extract_records(parquet_path: Path, max_n: int, seed: int = 42) -> tuple[np.ndarray, list[str]]:
    df = pd.read_parquet(parquet_path)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    raw_list, txt_list = [], []
    for idx in order:
        row = df.iloc[int(idx)]
        arr = np.load(io.BytesIO(row["timeseries"]))
        if arr.shape != (7, 168):
            continue
        precip = arr[1].astype(np.float32)
        if np.isnan(precip).any():
            continue
        # Crop 168 -> 128 centered around max peak
        p = int(np.argmax(precip))
        s = int(np.clip(p - LENGTH // 2, 0, 168 - LENGTH))
        p128 = precip[s : s + LENGTH]
        desc = row["description"]
        p_txt = str(desc.get("precipitation", "")).strip() if isinstance(desc, dict) else ""
        if not p_txt:
            continue
        raw_list.append(p128)
        txt_list.append(p_txt)
        if len(raw_list) >= max_n:
            break
    return np.stack(raw_list, axis=0), txt_list


def annotate_trace(x_norm: np.ndarray, x_raw: np.ndarray, real_txt: str) -> tuple[np.ndarray, np.ndarray, dict, str]:
    b_gt = median_filter(x_norm, size=25).astype(np.float32)
    r_gt = (x_norm - b_gt).astype(np.float32)

    peaks, props = find_peaks(r_gt, prominence=0.5, distance=10, width=1.0, rel_height=0.5)
    cand = []
    for k, c in enumerate(peaks):
        if x_raw[c] > RAW_THR:
            cand.append((float(props["prominences"][k]), int(c), float(props["widths"][k]), float(props["left_ips"][k]), float(props["right_ips"][k])))
    cand.sort(key=lambda t: t[0], reverse=True)
    selected = []
    for item in cand:
        if all(abs(item[1] - s[1]) >= 14 for s in selected):
            selected.append(item)
        if len(selected) >= MAX_EVENTS:
            break
    selected.sort(key=lambda t: t[1])

    ev_valid = np.zeros(MAX_EVENTS, dtype=np.int8)
    ev_center = np.zeros(MAX_EVENTS, dtype=np.int16)
    ev_ts = np.zeros(MAX_EVENTS, dtype=np.int16)
    ev_te = np.zeros(MAX_EVENTS, dtype=np.int16)
    ev_topo = np.zeros(MAX_EVENTS, dtype=np.int8)
    ev_pol = np.ones(MAX_EVENTS, dtype=np.int8)
    ev_prom = np.zeros(MAX_EVENTS, dtype=np.float32)
    all_p = [(int(peaks[k]), float(props["prominences"][k])) for k in range(len(peaks))]

    ev_cues = []
    for j, (prom, c, width, l_ip, r_ip) in enumerate(selected):
        has_twin = any(5 <= abs(c2 - c) <= 16 and p2 >= 0.45 * prom for c2, p2 in all_p)
        asym = abs((r_ip - c) - (c - l_ip)) / max(width, 1.0)
        if has_twin:
            topo = TOPO_DOUBLE
        elif width >= 8.5:
            topo = TOPO_PLATEAU
        elif asym >= 0.30:
            topo = TOPO_SKEWED
        else:
            topo = TOPO_SHARP

        ev_valid[j] = 1
        ev_center[j] = c
        ev_ts[j] = int(np.clip(np.floor(l_ip) - 2, 0, LENGTH - 1))
        ev_te[j] = int(np.clip(np.ceil(r_ip) + 2, 0, LENGTH - 1))
        if ev_te[j] <= ev_ts[j]:
            ev_te[j] = min(LENGTH - 1, ev_ts[j] + 4)
        ev_topo[j] = topo
        ev_prom[j] = float(r_gt[c])

        seg = 0 if c < 42 else (1 if c < 85 else 2)
        mod = "an extreme" if x_raw[c] >= RAW_SEV else "a moderate"
        ev_cues.append(f"It has {mod} rainfall spike {SEG_PHRASES[seg]}.")

    if not ev_cues:
        cap = f"{real_txt} Overall, no local spikes appear."
    else:
        cap = f"{real_txt} " + " ".join(ev_cues)

    return b_gt, r_gt, {
        "ev_valid": ev_valid, "ev_center": ev_center, "ev_ts": ev_ts, "ev_te": ev_te,
        "ev_topology": ev_topo, "ev_polarity": ev_pol, "ev_prominence": ev_prom,
    }, cap


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_raw_all, tr_txt_all = extract_records(TRACE_DIR / "train.parquet", max_n=17500, seed=42)
    te_raw, te_txt = extract_records(TRACE_DIR / "test.parquet", max_n=1000, seed=42)

    tr_raw, va_raw = tr_raw_all[:16000], tr_raw_all[16000:17500]
    tr_txt, va_txt = tr_txt_all[:16000], tr_txt_all[16000:17500]

    mu = float(np.mean(tr_raw))
    sd = float(np.std(tr_raw) + 1e-8)

    summary = {"mu": mu, "sd": sd, "raw_threshold": RAW_THR, "raw_severe": RAW_SEV, "splits": {}}
    for sp_name, sp_raw, sp_txt in [("train", tr_raw, tr_txt), ("val", va_raw, va_txt), ("test", te_raw, te_txt)]:
        sp_norm = ((sp_raw - mu) / sd).astype(np.float32)
        N = len(sp_norm)
        b_all = np.zeros((N, LENGTH), dtype=np.float32)
        r_all = np.zeros((N, LENGTH), dtype=np.float32)
        ev_valid = np.zeros((N, MAX_EVENTS), dtype=np.int8)
        ev_center = np.zeros((N, MAX_EVENTS), dtype=np.int16)
        ev_ts = np.zeros((N, MAX_EVENTS), dtype=np.int16)
        ev_te = np.zeros((N, MAX_EVENTS), dtype=np.int16)
        ev_topo = np.zeros((N, MAX_EVENTS), dtype=np.int8)
        ev_pol = np.zeros((N, MAX_EVENTS), dtype=np.int8)
        ev_prom = np.zeros((N, MAX_EVENTS), dtype=np.float32)
        caps = []
        for i in range(N):
            b_gt, r_gt, ev, cap = annotate_trace(sp_norm[i], sp_raw[i], sp_txt[i])
            b_all[i], r_all[i] = b_gt, r_gt
            ev_valid[i], ev_center[i], ev_ts[i], ev_te[i] = ev["ev_valid"], ev["ev_center"], ev["ev_ts"], ev["ev_te"]
            ev_topo[i], ev_pol[i], ev_prom[i] = ev["ev_topology"], ev["ev_polarity"], ev["ev_prominence"]
            caps.append(cap)

        np.save(OUT_DIR / f"{sp_name}_ts.npy", sp_norm[:, :, None])
        np.save(OUT_DIR / f"{sp_name}_text_caps.npy", np.array(caps, dtype=object))
        np.savez(
            OUT_DIR / f"{sp_name}_meta_gt.npz",
            b_gt=b_all, r_gt=r_all, raw_ts=sp_raw,
            ev_valid=ev_valid, ev_center=ev_center, ev_ts=ev_ts, ev_te=ev_te,
            ev_topology=ev_topo, ev_polarity=ev_pol, ev_prominence=ev_prom,
        )
        summary["splits"][sp_name] = {
            "n": int(N),
            "frac_gt_thr": float(np.mean(sp_raw.max(axis=1) > RAW_THR)),
            "frac_gt_sev": float(np.mean(sp_raw.max(axis=1) >= RAW_SEV)),
            "total_events": int(ev_valid.sum()),
        }
    (OUT_DIR / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
