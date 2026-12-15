"""Build & annotate Traffic-18k from public Caltrans SF Bay Area occupancy (traffic.csv).

Preserves the exact physical occupancy scale & threshold (0.097) and extreme rate (~70%
sequences with max >= 0.097) of E4GEN Transportation, scaled up 18.75x:
  - train : 18,000 (from first 70% of timeline)
  - val   :  1,500 (from next 12% of timeline)
  - test  :  1,000 (from last 18% of timeline)

Zero temporal overlap between splits; reuses deterministic morphology/segment annotation
from scripts/prepare_e4gen_transport.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_e4gen_transport import MAX_EVENTS, RAW_THRESHOLD, annotate_sample  # noqa: E402
from synthex.generator import LENGTH  # noqa: E402

SRC_CSV = Path(r"d:\极值增强文本生成插件\_archives\traffic_caltrans\traffic.csv")
OUT_DIR = ROOT / "data" / "traffic-18k"
SEED = 42


def slice_windows(mat: np.ndarray, t_start: int, t_end: int, stride: int = LENGTH) -> np.ndarray:
    """mat: (T, S) -> (N, 128) float32 non-overlapping windows dropping dead sensors."""
    wins = []
    for s in range(t_start, t_end - LENGTH + 1, stride):
        blk = mat[s : s + LENGTH, :].T  # (S, 128)
        std = blk.std(axis=1)
        keep = std >= 1e-4
        wins.append(blk[keep])
    return np.concatenate(wins, axis=0).astype(np.float32)


def sample_stratified(wins: np.ndarray, n_target: int, ext_rate: float, rng: np.random.Generator) -> np.ndarray:
    mx = wins.max(axis=1)
    idx_ext = np.where(mx >= RAW_THRESHOLD)[0]
    idx_nor = np.where(mx < RAW_THRESHOLD)[0]
    n_ext = min(int(round(n_target * ext_rate)), len(idx_ext))
    n_nor = min(n_target - n_ext, len(idx_nor))
    if n_ext + n_nor < n_target:
        # Top up from whichever pool still has items
        rem = n_target - (n_ext + n_nor)
        if len(idx_ext) - n_ext >= rem:
            n_ext += rem
        else:
            n_nor += rem
    sel_e = rng.choice(idx_ext, size=n_ext, replace=False)
    sel_n = rng.choice(idx_nor, size=n_nor, replace=False)
    sel = np.concatenate([sel_e, sel_n])
    rng.shuffle(sel)
    return wins[sel]


def build_split(name: str, raw_arr: np.ndarray, mu: float, sd: float, rng: np.random.Generator) -> dict:
    n = len(raw_arr)
    norm_arr = (raw_arr - mu) / sd
    b_gt = np.zeros((n, LENGTH), dtype=np.float32)
    r_gt = np.zeros((n, LENGTH), dtype=np.float32)
    ev_valid = np.zeros((n, MAX_EVENTS), dtype=bool)
    ev_center = np.zeros((n, MAX_EVENTS), dtype=np.int16)
    ev_ts = np.zeros((n, MAX_EVENTS), dtype=np.int16)
    ev_te = np.zeros((n, MAX_EVENTS), dtype=np.int16)
    ev_topology = np.zeros((n, MAX_EVENTS), dtype=np.int8)
    ev_polarity = np.zeros((n, MAX_EVENTS), dtype=np.int8)
    ev_prominence = np.zeros((n, MAX_EVENTS), dtype=np.float32)
    caps = []

    for i in range(n):
        b, r, meta_i, cap = annotate_sample(norm_arr[i], raw_arr[i], rng)
        b_gt[i] = b
        r_gt[i] = r
        ev_valid[i] = meta_i["ev_valid"]
        ev_center[i] = meta_i["ev_center"]
        ev_ts[i] = meta_i["ev_ts"]
        ev_te[i] = meta_i["ev_te"]
        ev_topology[i] = meta_i["ev_topology"]
        ev_polarity[i] = meta_i["ev_polarity"]
        ev_prominence[i] = meta_i["ev_prominence"]
        caps.append(cap)

    np.save(OUT_DIR / f"{name}_ts.npy", norm_arr[:, :, None].astype(np.float32))
    np.save(OUT_DIR / f"{name}_text_caps.npy", np.array(caps, dtype=object))
    np.savez(
        OUT_DIR / f"{name}_meta_gt.npz",
        b_gt=b_gt,
        r_gt=r_gt,
        ev_valid=ev_valid,
        ev_center=ev_center,
        ev_ts=ev_ts,
        ev_te=ev_te,
        ev_topology=ev_topology,
        ev_polarity=ev_polarity,
        ev_prominence=ev_prominence,
        raw_ts=raw_arr,
    )
    ext_frac = float((raw_arr.max(axis=1) >= RAW_THRESHOLD).mean())
    has_ev = float((ev_valid.sum(axis=1) > 0).mean())
    stats = {
        "n_samples": int(n),
        "n_events": int(ev_valid.sum()),
        "ext_seq_rate": ext_frac,
        "has_event_rate": has_ev,
        "raw_max_p50": float(np.median(raw_arr.max(axis=1))),
        "raw_max_p95": float(np.percentile(raw_arr.max(axis=1), 95)),
    }
    print(f"[{name:5s}] {stats}", flush=True)
    print(f"  sample[0]: {caps[0]}", flush=True)
    return stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    print(f"Loading {SRC_CSV}...", flush=True)
    df = pd.read_csv(SRC_CSV)
    num_cols = [c for c in df.columns if c != "date"]
    mat = df[num_cols].to_numpy(dtype=np.float32)
    T, S = mat.shape
    print(f"Loaded matrix: T={T}, sensors={S}, min={mat.min():.4f}, max={mat.max():.4f}", flush=True)

    t1 = int(T * 0.70)
    t2 = int(T * 0.82)
    tr_pool = slice_windows(mat, 0, t1, stride=LENGTH)
    va_pool = slice_windows(mat, t1, t2, stride=LENGTH)
    te_pool = slice_windows(mat, t2, T, stride=LENGTH)
    print(f"Pools: train={len(tr_pool)}, val={len(va_pool)}, test={len(te_pool)}", flush=True)
    for lbl, p in [("train_pool", tr_pool), ("val_pool", va_pool), ("test_pool", te_pool)]:
        print(f"  {lbl:10s}: raw ext_rate(>=0.097) = {(p.max(axis=1)>=RAW_THRESHOLD).mean()*100:.1f}%", flush=True)

    # Match E4GEN Transportation's ~70% extreme-sequence rate
    EXT_RATE = 0.70
    tr_raw = sample_stratified(tr_pool, 18000, EXT_RATE, rng)
    va_raw = sample_stratified(va_pool, 1500, EXT_RATE, rng)
    te_raw = sample_stratified(te_pool, 1000, EXT_RATE, rng)

    mu = float(tr_raw.mean())
    sd = float(tr_raw.std() + 1e-8)
    splits_meta = {
        "train": build_split("train", tr_raw, mu, sd, rng),
        "val": build_split("val", va_raw, mu, sd, rng),
        "test": build_split("test", te_raw, mu, sd, rng),
    }
    meta_out = {
        "source": "Caltrans PeMS SF Bay Area traffic.csv (Time-Series-Library)",
        "length": LENGTH,
        "raw_threshold": RAW_THRESHOLD,
        "target_ext_rate": EXT_RATE,
        "mu": mu,
        "sd": sd,
        "splits": splits_meta,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"Saved Traffic-18k to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
