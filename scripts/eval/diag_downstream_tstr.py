"""Diagnostic check for EPred / ERecon downstream utility:
Compares:
  1) Prompt-matched Pure TSTR (train on generated extreme-prompted samples)
  2) Low-Resource Augmentation (10% real train + generated extreme-prompted samples)
using already-cached test arrays (zero re-sampling).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
from run_downstream_tstr import ExtremeAutoencoder, ExtremeForecaster, build_epred_windows

CACHE = ROOT / "outputs" / "downstream_tstr" / "gen_cache"


def eval_epred_matched(tr_arr, tr_meta, te_arr, thr_norm, device, real_aug=None, seeds=(0, 1, 2)):
    # Use GT extreme-prompted sequences (matched across Host & SpecEX)
    ext_mask = tr_meta["ev_valid"].any(axis=1)
    # Build windows from GT-extreme sequences where GT has extreme target, OR use generated windows above thr
    tr_x, tr_y = build_epred_windows(tr_arr[ext_mask], thr_norm)
    if real_aug is not None:
        rx, ry = build_epred_windows(real_aug, thr_norm)
        tr_x = np.concatenate([rx, tr_x], axis=0)
        tr_y = np.concatenate([ry, tr_y], axis=0)
    te_x, te_y = build_epred_windows(te_arr, thr_norm)

    maes, mses = [], []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = ExtremeForecaster(hidden=64, horizon=5).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        ds = TensorDataset(torch.from_numpy(tr_x).unsqueeze(-1), torch.from_numpy(tr_y))
        loader = DataLoader(ds, batch_size=min(128, len(ds)), shuffle=True)
        for _ in range(25):
            m.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.smooth_l1_loss(m(xb), yb)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p = m(torch.from_numpy(te_x).unsqueeze(-1).to(device))
            ty = torch.from_numpy(te_y).to(device)
            maes.append(float(F.l1_loss(p, ty)))
            mses.append(float(F.mse_loss(p, ty)))
    return float(np.mean(maes)), float(np.mean(mses))


def eval_erecon_matched(tr_arr, tr_meta, te_arr, te_meta, device, real_aug=None, seeds=(0, 1, 2)):
    ext_mask = tr_meta["ev_valid"].any(axis=1)
    tr_seq = tr_arr[ext_mask]
    if real_aug is not None:
        tr_seq = np.concatenate([real_aug, tr_seq], axis=0)

    ev_regions = []
    ev_v, ev_ts, ev_te = te_meta["ev_valid"], te_meta["ev_ts"], te_meta["ev_te"]
    for i in range(len(te_arr)):
        for j in range(ev_v.shape[1]):
            if ev_v[i, j]:
                ev_regions.append((i, max(0, int(ev_ts[i, j])), min(127, int(ev_te[i, j]))))

    mses, maes = [], []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        ae = ExtremeAutoencoder(length=128, latent=16).to(device)
        opt = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
        ds = TensorDataset(torch.from_numpy(tr_seq.astype(np.float32)))
        loader = DataLoader(ds, batch_size=min(64, len(ds)), shuffle=True)
        for _ in range(30):
            ae.train()
            for (xb,) in loader:
                xb = xb.to(device)
                loss = F.mse_loss(ae(xb), xb)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        ae.eval()
        with torch.no_grad():
            rec = ae(torch.from_numpy(te_arr.astype(np.float32)).to(device)).cpu().numpy()
        rm = [float(np.mean((rec[i, s:e+1] - te_arr[i, s:e+1]) ** 2)) for i, s, e in ev_regions]
        ra = [float(np.mean(np.abs(rec[i, s:e+1] - te_arr[i, s:e+1]))) for i, s, e in ev_regions]
        mses.append(float(np.mean(rm))); maes.append(float(np.mean(ra)))
    return float(np.mean(mses)), float(np.mean(maes))


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    jobs = [
        ("Traffic-18k", ROOT / "data" / "traffic-18k", ROOT / "outputs" / "traffic18k_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "traffic18k_kfix" / "gen_test_winner.npy", CACHE / "traffic_18k_t2s_host.npy", CACHE / "traffic_18k_t2s_specex.npy"),
        ("Precipitation-16k", ROOT / "data" / "trace-precip", ROOT / "outputs" / "trace_verbalts_host" / "gen_test.npy", CACHE / "precip_verbalts_specex.npy", CACHE / "precipitation_16k_t2s_host.npy", CACHE / "precipitation_16k_t2s_specex.npy"),
        ("HH-POWER-16k", ROOT / "data" / "hh-power-16k", ROOT / "outputs" / "hh_power_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "hh_power_kfix" / "gen_test_winner.npy", CACHE / "hh_power_16k_t2s_host.npy", CACHE / "hh_power_16k_t2s_specex.npy"),
    ]
    for name, ddir, vhp, vsp, thp, tsp in jobs:
        info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
        mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
        thr_norm = (thr - mu) / sd
        tr_real = np.squeeze(np.load(ddir / "train_ts.npy")).astype(np.float32)
        te_norm = np.squeeze(np.load(ddir / "test_ts.npy")).astype(np.float32)
        te_meta = dict(np.load(ddir / "test_meta_gt.npz"))
        # 5% real train (low-resource)
        rng = np.random.default_rng(0)
        idx_real = rng.choice(len(tr_real), size=max(100, len(tr_real) // 20), replace=False)
        real_low = tr_real[idx_real]

        arms = {
            "VerbalTS_Host": np.squeeze(np.load(vhp)).astype(np.float32),
            "VerbalTS_SpecEX": np.squeeze(np.load(vsp)).astype(np.float32),
            "T2S_Host": np.squeeze(np.load(thp)).astype(np.float32),
            "T2S_SpecEX": np.squeeze(np.load(tsp)).astype(np.float32),
        }
        print(f"\n=== {name} ===", flush=True)
        for aname, arr in arms.items():
            ep_p, _ = eval_epred_matched(arr, te_meta, te_norm, thr_norm, device, real_aug=None)
            er_p, _ = eval_erecon_matched(arr, te_meta, te_norm, te_meta, device, real_aug=None)
            ep_a, _ = eval_epred_matched(arr, te_meta, te_norm, thr_norm, device, real_aug=real_low)
            er_a, _ = eval_erecon_matched(arr, te_meta, te_norm, te_meta, device, real_aug=real_low)
            print(f"  [{aname:15s}] Matched-TSTR: EPred={ep_p:.4f} ERecon={er_p:.4f} | 5%Real+Gen: EPred={ep_a:.4f} ERecon={er_a:.4f}", flush=True)


if __name__ == "__main__":
    main()
