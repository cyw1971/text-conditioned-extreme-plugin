"""TCEP-Bench: Text-Conditioned Extreme Preservation Benchmark.

Bridges E4GEN extreme-value physics (POT Tail-W1, Extreme TSTR-AE MSE, Severe-Hit)
with Text-to-TS alignment (Ext-F1, Norm-FAR, Sub-vs-Ext Separation, Seg-Acc,
CTTP, J-FTSD, ACCR-All, ACF-MAE).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wasserstein_distance
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "e4gen-transport"
OUT_EVAL = ROOT / "outputs" / "transport_plugin_v31"


class SeqAE(nn.Module):
    """Lightweight GRU Autoencoder for E4GEN Train-on-Synthetic-Test-on-Real (TSTR) Extreme MSE."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.enc = nn.GRU(1, hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(hidden * 2, hidden)
        self.dec = nn.GRU(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, 1)
        _, h = self.enc(x)
        h0 = torch.tanh(self.proj(torch.cat([h[0], h[1]], dim=-1))).unsqueeze(0)
        dec_in = torch.zeros_like(x)
        dec_in[:, 1:, :] = x[:, :-1, :]
        out, _ = self.dec(dec_in, h0)
        return self.head(out)


def compute_ext_tstr_mse(
    gen_norm: np.ndarray,
    gt_norm: np.ndarray,
    gt_raw: np.ndarray,
    thr: float,
    device: torch.device,
    seed: int = 0,
) -> tuple[float, float]:
    """Train SeqAE on generated series, evaluate Overall MSE and Extreme-Mask MSE on real series."""
    torch.manual_seed(seed)
    tr_x = torch.from_numpy(gen_norm[:, :, None].astype(np.float32))
    loader = DataLoader(TensorDataset(tr_x), batch_size=32, shuffle=True)
    model = SeqAE(hidden=32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(25):
        for (xb,) in loader:
            xb = xb.to(device)
            recon = model(xb)
            loss = nn.functional.mse_loss(recon, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        gt_t = torch.from_numpy(gt_norm[:, :, None].astype(np.float32)).to(device)
        recon_gt = model(gt_t)[:, :, 0].cpu().numpy()

    se = (recon_gt - gt_norm) ** 2
    overall_mse = float(np.mean(se))

    # Expanded extreme-time mask (+-2 steps around raw > thr), matching E4GEN
    raw_mask = gt_raw > thr
    exp_mask = np.zeros_like(raw_mask)
    for i in range(len(raw_mask)):
        v = np.convolve(raw_mask[i].astype(np.float32), np.ones(5, dtype=np.float32), mode="same")
        exp_mask[i] = v > 0.5
    ext_mse = float(np.mean(se[exp_mask])) if np.any(exp_mask) else overall_mse
    return overall_mse, ext_mse


def acf_vec(x: np.ndarray, max_lag: int = 12) -> np.ndarray:
    xc = x - x.mean(axis=1, keepdims=True)
    var = np.sum(xc ** 2, axis=1) + 1e-8
    return np.array([np.mean(np.sum(xc[:, :-lag] * xc[:, lag:], axis=1) / var) for lag in range(1, max_lag + 1)])


def eval_tcep_arm(
    name: str,
    gen_norm: np.ndarray,
    gt_norm: np.ndarray,
    gt_raw: np.ndarray,
    caps: list[str],
    meta_gt: dict,
    mu: float,
    sd: float,
    thr: float,
    cttp_accr_row: dict,
    device: torch.device,
) -> dict:
    gen_raw = gen_norm * sd + mu
    gt_max = gt_raw.max(axis=1)
    gen_max = gen_raw.max(axis=1)

    is_ext_gt = gt_max > thr
    is_ext_gen = gen_max > thr
    is_sev_gt = gt_max >= 0.16
    is_sev_gen = gen_max >= 0.16

    tp = np.sum(is_ext_gt & is_ext_gen)
    fp = np.sum((~is_ext_gt) & is_ext_gen)
    fn = np.sum(is_ext_gt & (~is_ext_gen))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    ext_f1 = float(2 * prec * rec / max(prec + rec, 1e-8))
    norm_far = float(np.mean(is_ext_gen[~is_ext_gt])) if np.any(~is_ext_gt) else 0.0
    sev_hit = float(np.mean(is_sev_gen[is_sev_gt])) if np.any(is_sev_gt) else 0.0

    # Sub-vs-Ext intensity calibration margin (Delta_sev)
    low_caps = [c.lower() for c in caps]
    is_txt_sev = np.array([any(w in c for w in ("extreme", "severe", "abruptly large", "threshold-exceeding")) for c in low_caps])
    is_txt_mod = np.array([any(w in c for w in ("moderate", "mild", "normal-range", "sub-threshold")) for c in low_caps])
    delta_sev = float(np.mean(gen_max[is_txt_sev]) - np.mean(gen_max[is_txt_mod])) if (np.any(is_txt_sev) and np.any(is_txt_mod)) else 0.0

    # Spatiotemporal alignment on annotated event samples
    has_ann = meta_gt["ev_valid"].sum(axis=1) > 0
    gt_arg = np.argmax(gt_raw, axis=1)
    gen_arg = np.argmax(gen_raw, axis=1)

    def to_seg(arr):
        return np.where(arr < 42, 0, np.where(arr < 85, 1, 2))

    seg_acc = float(np.mean(to_seg(gen_arg[has_ann]) == to_seg(gt_arg[has_ann])))
    loc_mae = float(np.mean(np.abs(gen_arg[has_ann] - gt_arg[has_ann])))
    amp_mae = float(np.mean(np.abs(gen_max[has_ann] - gt_max[has_ann])))

    # EVT POT Tail-W1@thr
    gt_exc = gt_raw[gt_raw > thr] - thr
    gen_exc = gen_raw[gen_raw > thr] - thr
    tail_w1 = float(wasserstein_distance(gt_exc, gen_exc)) if len(gen_exc) > 0 else float("nan")

    # E4GEN TSTR Extreme Reconstruction MSE
    tstr_all, tstr_ext = compute_ext_tstr_mse(gen_norm, gt_norm, gt_raw, thr, device, seed=0)

    acf_mae = float(np.mean(np.abs(acf_vec(gen_norm) - acf_vec(gt_norm))))

    return {
        # Pillar I
        "Ext-F1@0.097": ext_f1,
        "Norm-FAR@0.097": norm_far,
        "Sev-Hit@0.16": sev_hit,
        "Delta-Sev": delta_sev,
        # Pillar II
        "Seg-Acc": seg_acc,
        "Peak-Loc-MAE": loc_mae,
        "Peak-Amp-MAE": amp_mae,
        # Pillar III
        "POT-Tail-W1": tail_w1,
        "TSTR-Ext-MSE": tstr_ext,
        "TSTR-All-MSE": tstr_all,
        # Pillar IV
        "CTTP": float(cttp_accr_row["CTTP"]),
        "J-FTSD": float(cttp_accr_row["J-FTSD"]),
        "ACCR-All": float(cttp_accr_row["ACCR-All"]),
        "ACF-MAE": acf_mae,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu = float(meta_info["mu"])
    sd = float(meta_info["sd"])
    thr = float(meta_info["raw_threshold"])

    gt_norm = np.load(DATA / "test_ts.npy")[:, :, 0]
    meta_gt = dict(np.load(DATA / "test_meta_gt.npz"))
    gt_raw = meta_gt["raw_ts"]
    caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]

    cttp_accr = json.loads((OUT_EVAL / "e4gen_transport_cttp_accr.json").read_text(encoding="utf-8"))["test_metrics"]

    arms = {
        "GT (Oracle)": gt_norm,
        "VerbalTS": np.load(ROOT / "outputs" / "transport_verbalts_host" / "gen_test.npy"),
        "V3.1 (t_lock=0)": np.load(OUT_EVAL / "no_lock" / "gen_test.npy"),
        "V3.1 (t_lock=4)": np.load(OUT_EVAL / "gen_test.npy"),
        "V3.1 (smooth_out)": np.load(OUT_EVAL / "smooth_out" / "gen_test.npy"),
    }

    results = {}
    for name, arr in arms.items():
        results[name] = eval_tcep_arm(name, arr, gt_norm, gt_raw, caps, meta_gt, mu, sd, thr, cttp_accr[name], device)

    (OUT_EVAL / "tcep_bench_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
