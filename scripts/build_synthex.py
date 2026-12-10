"""Build Synth-EX dataset splits under data/synth-ex/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthex import (
    LENGTH,
    REGIME_EXT,
    REGIME_NONE,
    REGIME_SUB,
    SEGMENTS,
    THETA_EXT,
    THETA_VIS,
    generate_counterfactual_quads,
    generate_split,
)

OUT = ROOT / "data" / "synth-ex"
SEED = 42


def save_split(name: str, ts: np.ndarray, caps: np.ndarray, meta: dict) -> dict:
    np.save(OUT / f"{name}_ts.npy", ts)
    np.save(OUT / f"{name}_text_caps.npy", caps)
    np.savez(OUT / f"{name}_meta_gt.npz", **meta)
    valid = meta["ev_valid"]
    regs = meta["ev_regime"][valid]
    summary = {
        "n_samples": int(ts.shape[0]),
        "n_events": int(valid.sum()),
        "n_sub_threshold": int((regs == REGIME_SUB).sum()),
        "n_extreme": int((regs == REGIME_EXT).sum()),
        "ts_min": float(ts.min()),
        "ts_max": float(ts.max()),
    }
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    splits_spec = [
        ("train", 20000, "id"),
        ("val", 2000, "id"),
        ("test_id", 1000, "id"),
        ("test_extreme", 1000, "extreme"),
        ("test_morph_sub", 1000, "morph_sub"),
    ]

    stats = {}
    for name, n, mode in splits_spec:
        ts, caps, meta = generate_split(n, mode, rng)
        stats[name] = save_split(name, ts, caps, meta)
        print(f"[{name:15s}] {stats[name]}")
        print(f"  sample caption: {caps[0]}")

    cf_ts, cf_caps, cf_meta = generate_counterfactual_quads(250, rng)
    stats["test_cf"] = save_split("test_cf", cf_ts, cf_caps, cf_meta)
    print(f"[{'test_cf':15s}] {stats['test_cf']}")
    for k in range(4):
        print(f"  cf[{k}]: {cf_caps[k]}")

    meta_json = {
        "length": LENGTH,
        "segments": SEGMENTS,
        "theta_vis": THETA_VIS,
        "theta_ext": THETA_EXT,
        "regimes": {"none": REGIME_NONE, "sub_threshold": REGIME_SUB, "extreme": REGIME_EXT},
        "splits": stats,
    }
    (OUT / "meta.json").write_text(json.dumps(meta_json, indent=2), encoding="utf-8")
    print(f"Saved Synth-EX to {OUT}")


if __name__ == "__main__":
    main()
