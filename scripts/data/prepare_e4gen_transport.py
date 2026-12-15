"""Prepare & annotate E4GEN Transportation dataset (L=144 -> 128) for VerbalTS + STFT Extreme Plugin.

Uses E4GEN's official upper extreme threshold (0.097 in raw occupancy space) together
with median-filter baseline decomposition and peak morphology detection to produce:
  - {train,val,test}_ts.npy         : globally standardized (N, 128, 1)
  - {train,val,test}_text_caps.npy  : diverse traffic-domain natural-language captions
  - {train,val,test}_meta_gt.npz    : b_gt, r_gt, ev_valid, ev_center, ev_ts, ev_te,
                                      ev_topology, ev_polarity, ev_prominence, raw_ts
  - meta.json                       : normalization stats & split summary
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from synthex.generator import LENGTH, TOPO_DOUBLE, TOPO_PLATEAU, TOPO_SHARP, TOPO_SKEWED

SRC_NPY = Path(
    r"d:\极值增强文本生成插件\_archives\E4GEN\Data\Extreme_Data\Transportation\transportation_seq_144_sample_1320.npy"
)
OUT_DIR = ROOT / "data" / "e4gen-transport"
RAW_THRESHOLD = 0.097
MAX_EVENTS = 3

SEG_PHRASES = {
    0: ["at the beginning", "in the early stage", "near the start", "during the initial phase"],
    1: ["in the middle", "around the mid-section", "during the central part", "midway through"],
    2: ["at the end", "towards the end", "in the final stage", "near the tail"],
}
EXTREME_MODS = ["an extreme", "a severe", "an abruptly large", "a threshold-exceeding"]
SUB_MODS = ["a moderate", "a mild", "a normal-range", "a visible yet sub-threshold"]
TOPO_WORDS = {
    TOPO_SHARP: ["sharp traffic spike", "narrow congestion surge", "impulsive occupancy peak"],
    TOPO_SKEWED: ["skewed traffic surge", "asymmetric congestion spike", "steep-onset peak"],
    TOPO_DOUBLE: ["double-peak congestion wave", "twin-peak traffic surge", "paired occupancy spikes"],
    TOPO_PLATEAU: ["sustained plateau surge", "broad congestion plateau", "flat-topped traffic peak"],
}
BG_INTROS = [
    "Traffic occupancy follows a smooth baseline trajectory.",
    "The road sensor records a steady underlying flow.",
    "Hourly traffic density evolves along a calm background.",
    "Vehicular occupancy exhibits a gradual diurnal baseline.",
]
NO_EVENT_TAILS = [
    "Overall, the sequence remains smooth with no local spikes.",
    "No localized peaks appear and traffic stays in the normal regime.",
    "There are no local spikes across the entire window.",
]


def crop_144_to_128(raw: np.ndarray) -> np.ndarray:
    """Crop each (144,) series to (128,) centered around its max peak without clipping."""
    N, L = raw.shape
    out = np.zeros((N, LENGTH), dtype=np.float32)
    max_start = L - LENGTH  # 16
    for i in range(N):
        p = int(np.argmax(raw[i]))
        s = int(np.clip(p - LENGTH // 2, 0, max_start))
        out[i] = raw[i, s : s + LENGTH]
    return out


def annotate_sample(
    x_norm: np.ndarray,
    x_raw: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict, str]:
    b_gt = median_filter(x_norm, size=25).astype(np.float32)
    r_gt = (x_norm - b_gt).astype(np.float32)

    peaks, props = find_peaks(r_gt, prominence=0.65, distance=10, width=1.0, rel_height=0.5)
    # Keep peaks that exceed E4GEN raw threshold 0.097 (or strong standardized residual)
    cand = []
    for idx_p, c in enumerate(peaks):
        if x_raw[c] > RAW_THRESHOLD or r_gt[c] >= 1.80:
            prom = float(props["prominences"][idx_p])
            width = float(props["widths"][idx_p])
            l_ip = float(props["left_ips"][idx_p])
            r_ip = float(props["right_ips"][idx_p])
            cand.append((prom, int(c), width, l_ip, r_ip))

    # Sort by prominence descending, keep up to MAX_EVENTS separated by >= 14 steps
    cand.sort(key=lambda t: t[0], reverse=True)
    selected = []
    for item in cand:
        c = item[1]
        if all(abs(c - s[1]) >= 14 for s in selected):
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

    # All candidate peaks for double-peak check
    all_p_set = [(int(peaks[k]), float(props["prominences"][k])) for k in range(len(peaks))]

    ev_sentences = []
    for j, (prom, c, width, l_ip, r_ip) in enumerate(selected):
        has_twin = any(
            5 <= abs(c2 - c) <= 16 and p2 >= 0.45 * prom for c2, p2 in all_p_set
        )
        asym = abs((r_ip - c) - (c - l_ip)) / max(width, 1.0)
        if has_twin:
            topo = TOPO_DOUBLE
        elif width >= 8.5:
            topo = TOPO_PLATEAU
        elif asym >= 0.30:
            topo = TOPO_SKEWED
        else:
            topo = TOPO_SHARP

        ts = int(np.clip(np.floor(l_ip) - 2, 0, LENGTH - 1))
        te = int(np.clip(np.ceil(r_ip) + 2, 0, LENGTH - 1))
        if te <= ts:
            te = min(LENGTH - 1, ts + 4)

        ev_valid[j] = 1
        ev_center[j] = c
        ev_ts[j] = ts
        ev_te[j] = te
        ev_topo[j] = topo
        ev_pol[j] = 1
        ev_prom[j] = float(r_gt[c])

        seg = 0 if c < 42 else (1 if c < 85 else 2)
        seg_txt = rng.choice(SEG_PHRASES[seg])
        is_severe = (x_raw[c] >= 0.16) or (r_gt[c] >= 2.2)
        mod_txt = rng.choice(EXTREME_MODS if is_severe else SUB_MODS)
        topo_txt = rng.choice(TOPO_WORDS[topo])
        ev_sentences.append(f"It exhibits {mod_txt} {topo_txt} {seg_txt}.")

    intro = rng.choice(BG_INTROS)
    if not ev_sentences:
        caption = f"{intro} {rng.choice(NO_EVENT_TAILS)}"
    else:
        caption = f"{intro} " + " ".join(ev_sentences)

    ev_dict = {
        "ev_valid": ev_valid,
        "ev_center": ev_center,
        "ev_ts": ev_ts,
        "ev_te": ev_te,
        "ev_topology": ev_topo,
        "ev_polarity": ev_pol,
        "ev_prominence": ev_prom,
    }
    return b_gt, r_gt, ev_dict, caption


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = np.load(SRC_NPY)[:, :, 0].astype(np.float32)  # (1320, 144)
    raw_128 = crop_144_to_128(raw)  # (1320, 128)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(raw_128))
    splits = {
        "train": perm[:960],
        "val": perm[960:1080],
        "test": perm[1080:],
    }

    tr_raw = raw_128[splits["train"]]
    mu = float(np.mean(tr_raw))
    sd = float(np.std(tr_raw) + 1e-8)

    summary = {
        "source": str(SRC_NPY),
        "n_total": int(len(raw_128)),
        "length": LENGTH,
        "mu": mu,
        "sd": sd,
        "raw_threshold": RAW_THRESHOLD,
        "splits": {},
    }

    for sp_name, idx in splits.items():
        sp_raw = raw_128[idx]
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
            b_gt, r_gt, ev, cap = annotate_sample(sp_norm[i], sp_raw[i], rng)
            b_all[i] = b_gt
            r_all[i] = r_gt
            ev_valid[i] = ev["ev_valid"]
            ev_center[i] = ev["ev_center"]
            ev_ts[i] = ev["ev_ts"]
            ev_te[i] = ev["ev_te"]
            ev_topo[i] = ev["ev_topology"]
            ev_pol[i] = ev["ev_polarity"]
            ev_prom[i] = ev["ev_prominence"]
            caps.append(cap)

        np.save(OUT_DIR / f"{sp_name}_ts.npy", sp_norm[:, :, None])
        np.save(OUT_DIR / f"{sp_name}_text_caps.npy", np.array(caps, dtype=object))
        np.savez(
            OUT_DIR / f"{sp_name}_meta_gt.npz",
            b_gt=b_all,
            r_gt=r_all,
            raw_ts=sp_raw,
            ev_valid=ev_valid,
            ev_center=ev_center,
            ev_ts=ev_ts,
            ev_te=ev_te,
            ev_topology=ev_topo,
            ev_polarity=ev_pol,
            ev_prominence=ev_prom,
        )

        has_ev = (ev_valid.sum(axis=1) > 0)
        has_raw_ext = (sp_raw.max(axis=1) > RAW_THRESHOLD)
        topo_vals, topo_cnts = np.unique(ev_topo[ev_valid == 1], return_counts=True)
        summary["splits"][sp_name] = {
            "n": int(N),
            "frac_annotated_event": float(np.mean(has_ev)),
            "frac_raw_gt_097": float(np.mean(has_raw_ext)),
            "total_events": int(ev_valid.sum()),
            "topo_counts": {str(int(k)): int(v) for k, v in zip(topo_vals, topo_cnts)},
        }

    (OUT_DIR / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
