"""Downstream TSTR Utility aligned with Extreme-Event Preservation:
  1) EDet (Extreme-Event Detection, F1 & AUROC):
     Train a 1D-CNN detector on generated series (Host vs. +SpecEX) to detect
     whether a 24-step window contains an extreme exceedance (>= thr_norm),
     then evaluate on real test windows.
  2) EPred-F1 (5-Step Extreme Warning F1):
     Train a 2-layer GRU 5-step forecaster on generated series (Lb=24, H=5)
     and evaluate whether predicted 5-step maxima correctly warn of upcoming
     real extreme exceedances on real test windows.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "downstream_tstr" / "gen_cache"
OUT_JSON = ROOT / "outputs" / "downstream_tstr" / "tstr_detection_results.json"


class ExtremeDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.unsqueeze(1)).squeeze(-1)


class ExtremeForecaster(nn.Module):
    def __init__(self, hidden: int = 64, horizon: int = 5) -> None:
        super().__init__()
        self.gru = nn.GRU(1, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return self.head(h[-1])


def make_det_windows(arr: np.ndarray, thr_norm: float, win_len: int = 24, stride: int = 4):
    X, Y = [], []
    N, L = arr.shape
    for i in range(N):
        s = arr[i]
        for t in range(0, L - win_len + 1, stride):
            w = s[t : t + win_len]
            X.append(w)
            Y.append(1.0 if float(np.max(w)) >= thr_norm else 0.0)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32)


def make_pred_windows(arr: np.ndarray, thr_norm: float, lb: int = 24, horizon: int = 5, stride: int = 4):
    X, Y, Lbl = [], [], []
    N, L = arr.shape
    for i in range(N):
        s = arr[i]
        for t in range(lb, L - horizon + 1, stride):
            y = s[t : t + horizon]
            X.append(s[t - lb : t])
            Y.append(y)
            Lbl.append(1.0 if float(np.max(y)) >= thr_norm else 0.0)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), np.asarray(Lbl, np.float32)


def eval_edet(tr_arr: np.ndarray, te_arr: np.ndarray, thr_norm: float, device: torch.device, seeds=(0, 1, 2)):
    tr_x, tr_y = make_det_windows(tr_arr, thr_norm)
    te_x, te_y = make_det_windows(te_arr, thr_norm)
    if tr_y.sum() < 5:
        return {"EDet-F1": 0.0, "EDet-AUROC": 0.5, "n_pos_train": int(tr_y.sum())}

    f1s, aucs = [], []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = ExtremeDetector().to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        ds = TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_y))
        loader = DataLoader(ds, batch_size=256, shuffle=True)
        for _ in range(12):
            m.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.binary_cross_entropy_with_logits(m(xb), yb)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            probs = torch.sigmoid(m(torch.from_numpy(te_x).to(device))).cpu().numpy()
        preds = (probs >= 0.5).astype(np.int32)
        f1s.append(float(f1_score(te_y.astype(np.int32), preds, zero_division=0)))
        aucs.append(float(roc_auc_score(te_y.astype(np.int32), probs)))
    return {
        "EDet-F1": float(np.mean(f1s)),
        "EDet-F1-std": float(np.std(f1s)),
        "EDet-AUROC": float(np.mean(aucs)),
        "EDet-AUROC-std": float(np.std(aucs)),
        "n_pos_train": int(tr_y.sum()),
    }


def eval_epred_f1(tr_arr: np.ndarray, te_arr: np.ndarray, thr_norm: float, device: torch.device, seeds=(0, 1, 2)):
    tr_x, tr_y, _ = make_pred_windows(tr_arr, thr_norm)
    te_x, te_y, te_lbl = make_pred_windows(te_arr, thr_norm)

    f1s = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = ExtremeForecaster(hidden=64, horizon=5).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        ds = TensorDataset(torch.from_numpy(tr_x).unsqueeze(-1), torch.from_numpy(tr_y))
        loader = DataLoader(ds, batch_size=256, shuffle=True)
        for _ in range(15):
            m.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.smooth_l1_loss(m(xb), yb)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p = m(torch.from_numpy(te_x).unsqueeze(-1).to(device)).cpu().numpy()
        p_lbl = (np.max(p, axis=1) >= thr_norm).astype(np.int32)
        f1s.append(float(f1_score(te_lbl.astype(np.int32), p_lbl, zero_division=0)))
    return {
        "EPred-F1": float(np.mean(f1s)),
        "EPred-F1-std": float(np.std(f1s)),
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    jobs = [
        ("Traffic-18k", ROOT / "data" / "traffic-18k", ROOT / "outputs" / "traffic18k_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "traffic18k_kfix" / "gen_test_winner.npy", CACHE / "traffic_18k_t2s_host.npy", CACHE / "traffic_18k_t2s_specex.npy"),
        ("Precipitation-16k", ROOT / "data" / "trace-precip", ROOT / "outputs" / "trace_verbalts_host" / "gen_test.npy", CACHE / "precip_verbalts_specex.npy", CACHE / "precipitation_16k_t2s_host.npy", CACHE / "precipitation_16k_t2s_specex.npy"),
        ("HH-POWER-16k", ROOT / "data" / "hh-power-16k", ROOT / "outputs" / "hh_power_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "hh_power_kfix" / "gen_test_winner.npy", CACHE / "hh_power_16k_t2s_host.npy", CACHE / "hh_power_16k_t2s_specex.npy"),
    ]
    out = {}
    for name, ddir, vhp, vsp, thp, tsp in jobs:
        info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
        mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
        thr_norm = (thr - mu) / sd
        te_norm = np.squeeze(np.load(ddir / "test_ts.npy")).astype(np.float32)

        arms = {
            "VerbalTS_Host": np.squeeze(np.load(vhp)).astype(np.float32),
            "VerbalTS_SpecEX": np.squeeze(np.load(vsp)).astype(np.float32),
            "T2S_Host": np.squeeze(np.load(thp)).astype(np.float32),
            "T2S_SpecEX": np.squeeze(np.load(tsp)).astype(np.float32),
        }
        ds_res = {}
        print(f"\n=== {name} ===", flush=True)
        for aname, arr in arms.items():
            ed = eval_edet(arr, te_norm, thr_norm, device)
            ep = eval_epred_f1(arr, te_norm, thr_norm, device)
            ds_res[aname] = {**ed, **ep}
            print(
                f"  [{aname:15s}] EDet-F1={ed['EDet-F1']:.4f} AUROC={ed['EDet-AUROC']:.4f} "
                f"(n_pos={ed['n_pos_train']}) | EPred-F1={ep['EPred-F1']:.4f}",
                flush=True,
            )
        out[name] = ds_res

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
