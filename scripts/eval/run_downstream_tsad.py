"""Downstream Utility (RQ4): Synthetic Extreme Anomaly Augmentation for
Time-Series Anomaly Detection (TSAD).

Two realistic protocols across all four real-world benchmarks:
  1) Zero-Real-Anomaly (Normal-Anchored TSTR-AD):
     Train a segment anomaly detector (1D-CNN with signed & magnitude channels)
     on abundant real normal segments (y=0) + generator-synthesized extreme
     segments (y=1, Host vs. +SpecEX), then evaluate on real test segments.
  2) Few-Shot Augmentation (50 real anomalies + generated extreme anomalies):
     Compare Real-Only (50 real anomalies) vs. +Host vs. +SpecEX augmentation.

Metrics (standard TSAD literature):
  - F1* (optimal threshold F1 along PR curve, following OmniAnomaly / Anomaly Transformer)
  - AUPRC (Area Under Precision-Recall Curve, threshold-independent for imbalanced AD)
  - AUROC (Area Under ROC Curve)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "downstream_tstr" / "gen_cache"
OUT_JSON = ROOT / "outputs" / "downstream_tstr" / "tsad_results.json"


class SegAnomalyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = torch.stack([x, x.abs()], dim=1)
        h = self.net(inp)
        feat = torch.cat([h.amax(dim=-1), h.mean(dim=-1)], dim=-1)
        return self.head(feat).squeeze(-1)


def extract_segments(arr: np.ndarray, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros((len(arr), 3), dtype=np.float32)
    bounds = [(0, 42), (42, 85), (85, 128)]
    ev_v, ev_ts, ev_te = meta["ev_valid"], meta["ev_ts"], meta["ev_te"]
    for i in range(len(arr)):
        for j in range(ev_v.shape[1]):
            if ev_v[i, j]:
                mid = 0.5 * (int(ev_ts[i, j]) + int(ev_te[i, j]))
                for s, (a, b) in enumerate(bounds):
                    if a <= mid < b:
                        y[i, s] = 1.0
    xs, ys = [], []
    for s, (a, b) in enumerate(bounds):
        seg = arr[:, a:b]
        if seg.shape[1] == 42:
            seg = np.pad(seg, ((0, 0), (0, 1)), mode="edge")
        xs.append(seg)
        ys.append(y[:, s])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def train_eval_segad(tr_x: np.ndarray, tr_y: np.ndarray, te_x: np.ndarray, te_y: np.ndarray, device: torch.device, seeds=(0, 1, 2)):
    tx = torch.from_numpy(te_x.astype(np.float32)).to(device)
    yt = te_y.astype(np.int32)
    f1s, f1_stars, aps, aucs = [], [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        m = SegAnomalyCNN().to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        ds = TensorDataset(torch.from_numpy(tr_x.astype(np.float32)), torch.from_numpy(tr_y.astype(np.float32)))
        loader = DataLoader(ds, batch_size=min(256, len(ds)), shuffle=True)
        for _ in range(20):
            m.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.binary_cross_entropy_with_logits(m(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            pr = torch.sigmoid(m(tx)).cpu().numpy()
        f1s.append(float(f1_score(yt, (pr >= 0.5).astype(int), zero_division=0)))
        f1_stars.append(float(max(f1_score(yt, (pr >= th).astype(int), zero_division=0) for th in np.linspace(0.05, 0.95, 19))))
        aps.append(float(average_precision_score(yt, pr)))
        aucs.append(float(roc_auc_score(yt, pr)))
    return {
        "F1@0.5": float(np.mean(f1s)),
        "F1*": float(np.mean(f1_stars)),
        "F1*_std": float(np.std(f1_stars, ddof=0)),
        "AUPRC": float(np.mean(aps)),
        "AUPRC_std": float(np.std(aps, ddof=0)),
        "AUROC": float(np.mean(aucs)),
        "AUROC_std": float(np.std(aucs, ddof=0)),
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    jobs = [
        ("Traffic-18k", ROOT / "data" / "traffic-18k", ROOT / "outputs" / "traffic18k_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "traffic18k_kfix" / "gen_test_winner.npy", CACHE / "traffic_18k_t2s_host.npy", CACHE / "traffic_18k_t2s_specex.npy"),
        ("Precipitation-16k", ROOT / "data" / "trace-precip", ROOT / "outputs" / "trace_verbalts_host" / "gen_test.npy", CACHE / "precip_verbalts_specex.npy", CACHE / "precipitation_16k_t2s_host.npy", CACHE / "precipitation_16k_t2s_specex.npy"),
        ("HH-POWER-16k", ROOT / "data" / "hh-power-16k", ROOT / "outputs" / "hh_power_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "hh_power_kfix" / "gen_test_winner.npy", CACHE / "hh_power_16k_t2s_host.npy", CACHE / "hh_power_16k_t2s_specex.npy"),
        ("Grid-Freq-16k", ROOT / "data" / "grid-freq-16k", ROOT / "outputs" / "gridfreq16k_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "gridfreq16k_kfix" / "gen_test_winner.npy", ROOT / "outputs" / "t2s_real" / "grid_freq_16k" / "gen_test_host.npy", ROOT / "outputs" / "t2s_real" / "grid_freq_16k" / "gen_test_specex.npy"),
    ]

    results = {}
    for name, ddir, vh, vs, th, ts in jobs:
        tr_raw = np.load(ddir / "train_ts.npy")[:, :, 0]
        tr_meta = dict(np.load(ddir / "train_meta_gt.npz"))
        te_raw = np.load(ddir / "test_ts.npy")[:, :, 0]
        te_meta = dict(np.load(ddir / "test_meta_gt.npz"))

        tr_sx, tr_sy = extract_segments(tr_raw, tr_meta)
        rn_all = tr_sx[tr_sy < 0.5]
        ra_all = tr_sx[tr_sy > 0.5]
        rng = np.random.default_rng(0)
        ra_50 = ra_all[rng.choice(len(ra_all), 50, replace=False)]
        rn_50 = rn_all[rng.choice(len(rn_all), 50, replace=False)]

        te_x, te_y = extract_segments(te_raw, te_meta)
        ds_res = {
            "RealOnly_50": train_eval_segad(np.concatenate([rn_50, ra_50]), np.concatenate([np.zeros(50), np.ones(50)]), te_x, te_y, device)
        }
        print(f"\n=== {name} ===", flush=True)
        print(f"  RealOnly(50)       | F1*={ds_res['RealOnly_50']['F1*']:.3f} AUPRC={ds_res['RealOnly_50']['AUPRC']:.3f} AUROC={ds_res['RealOnly_50']['AUROC']:.3f}", flush=True)

        for mname, p in [("VerbalTS_Host", vh), ("VerbalTS_SpecEX", vs), ("T2S_Host", th), ("T2S_SpecEX", ts)]:
            arr = np.load(p)
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            gx, gy = extract_segments(arr, te_meta)
            ga = gx[gy > 0.5]
            rn_zero = rn_all[rng.choice(len(rn_all), len(ga), replace=False)]
            res_zero = train_eval_segad(
                np.concatenate([rn_zero, ga]),
                np.concatenate([np.zeros(len(rn_zero)), np.ones(len(ga))]),
                te_x, te_y, device,
            )
            rn_few = rn_all[rng.choice(len(rn_all), len(ga) + 50, replace=False)]
            res_few = train_eval_segad(
                np.concatenate([rn_few, ra_50, ga]),
                np.concatenate([np.zeros(len(rn_few)), np.ones(50 + len(ga))]),
                te_x, te_y, device,
            )
            ds_res[mname] = {"zero_real_anom": res_zero, "few_shot_50": res_few}
            print(
                f"  {mname:15s} | ZeroReal: F1*={res_zero['F1*']:.3f} AUPRC={res_zero['AUPRC']:.3f} AUROC={res_zero['AUROC']:.3f} | "
                f"FewShot50: F1*={res_few['F1*']:.3f} AUPRC={res_few['AUPRC']:.3f} AUROC={res_few['AUROC']:.3f}",
                flush=True,
            )
        results[name] = ds_res

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
