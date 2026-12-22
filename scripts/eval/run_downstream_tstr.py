"""E4GEN-style Downstream Utility (TSTR: Train-on-Synthetic, Test-on-Real)
on all three real-world benchmarks:
  - Traffic-18k (thr=0.097 occ.)
  - Precipitation-16k (thr=2.0 mm/hr)
  - HH-POWER-16k (thr=2.4905 kW)
Across both frozen hosts: VerbalTS (Diffusion) and T2S (Flow Matching).

Metrics (following E4GEN Appendix L.2):
  - EPred (downarrow): 5-step ahead forecasting (Lb=24, H=5) trained on generated
    extreme-target windows and evaluated on real test extreme-target windows.
  - ERecon (downarrow): 1D-Conv Autoencoder reconstruction trained on generated
    extreme-containing series and evaluated strictly on real test extreme-event
    regions [ev_ts, ev_te] from test_meta_gt.npz.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(ROOT / "src"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
    str(ROOT / "scripts" / "kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_pure_nonmorph_precip import encode_qwen
from run_t2s_real_all import pool_qwen, sample_t2s_v0
from test_t2s_precip_latent_awfg import sample_t2s_precip_aligned
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj
from train_verbalts_host import SynthEXVerbalTS
from tune_real_3axis_val import _ddim_sample_with_plugin

OUT_DIR = ROOT / "outputs" / "downstream_tstr"
CACHE_DIR = OUT_DIR / "gen_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Downstream Models (EPred GRU Forecaster & ERecon 1D-Conv Autoencoder)
# ---------------------------------------------------------------------------
class ExtremeForecaster(nn.Module):
    def __init__(self, hidden: int = 64, horizon: int = 5) -> None:
        super().__init__()
        self.gru = nn.GRU(1, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, Lb, 1)
        _, h = self.gru(x)
        return self.head(h[-1])  # (B, H)


class ExtremeAutoencoder(nn.Module):
    def __init__(self, length: int = 128, latent: int = 16) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),   # 64
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),  # 32
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, stride=2, padding=2),  # 16
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * (length // 8), latent),
        )
        self.dec_fc = nn.Linear(latent, 64 * (length // 8))
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose1d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(32, 1, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L)
        z = self.enc(x.unsqueeze(1))
        h = F.gelu(self.dec_fc(z)).view(x.shape[0], 64, -1)
        return self.dec_conv(h).squeeze(1)


def build_epred_windows(arr_norm: np.ndarray, thr_norm: float, lb: int = 24, horizon: int = 5):
    X_list, Y_list = [], []
    N, L = arr_norm.shape
    for i in range(N):
        s = arr_norm[i]
        for t in range(lb, L - horizon + 1):
            y = s[t : t + horizon]
            if float(np.max(y)) >= thr_norm:
                X_list.append(s[t - lb : t])
                Y_list.append(y)
    if len(X_list) < 32:
        # Fallback to top-25% highest-target windows if a host rarely crosses thr_norm
        all_x, all_y, all_m = [], [], []
        for i in range(N):
            s = arr_norm[i]
            for t in range(lb, L - horizon + 1):
                y = s[t : t + horizon]
                all_x.append(s[t - lb : t])
                all_y.append(y)
                all_m.append(float(np.max(y)))
        order = np.argsort(all_m)[::-1][: max(64, len(all_m) // 4)]
        return np.asarray(all_x, np.float32)[order], np.asarray(all_y, np.float32)[order]
    return np.asarray(X_list, np.float32), np.asarray(Y_list, np.float32)


def eval_epred(
    train_norm: np.ndarray,
    real_test_norm: np.ndarray,
    thr_norm: float,
    device: torch.device,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict:
    tr_x, tr_y = build_epred_windows(train_norm, thr_norm)
    te_x, te_y = build_epred_windows(real_test_norm, thr_norm)

    maes, mses = [], []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = ExtremeForecaster(hidden=64, horizon=5).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        ds = TensorDataset(torch.from_numpy(tr_x).unsqueeze(-1), torch.from_numpy(tr_y))
        loader = DataLoader(ds, batch_size=min(128, len(ds)), shuffle=True)
        for _ in range(25):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                loss = F.smooth_l1_loss(pred, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            tx = torch.from_numpy(te_x).unsqueeze(-1).to(device)
            ty = torch.from_numpy(te_y).to(device)
            p = model(tx)
            maes.append(float(F.l1_loss(p, ty)))
            mses.append(float(F.mse_loss(p, ty)))
    return {
        "EPred-MAE": float(np.mean(maes)),
        "EPred-MAE-std": float(np.std(maes)),
        "EPred-MSE": float(np.mean(mses)),
        "EPred-MSE-std": float(np.std(mses)),
        "n_train_win": int(len(tr_x)),
        "n_test_win": int(len(te_x)),
    }


def eval_erecon(
    train_norm: np.ndarray,
    real_test_norm: np.ndarray,
    te_meta: dict,
    thr_norm: float,
    device: torch.device,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict:
    mask_ext = np.max(train_norm, axis=1) >= thr_norm
    if int(mask_ext.sum()) < 32:
        order = np.argsort(np.max(train_norm, axis=1))[::-1][: max(64, len(train_norm) // 4)]
        tr_arr = train_norm[order]
    else:
        tr_arr = train_norm[mask_ext]

    # Real test event regions
    ev_regions = []
    ev_valid = te_meta["ev_valid"]
    ev_ts, ev_te = te_meta["ev_ts"], te_meta["ev_te"]
    for i in range(len(real_test_norm)):
        for j in range(ev_valid.shape[1]):
            if ev_valid[i, j]:
                s, e = max(0, int(ev_ts[i, j])), min(127, int(ev_te[i, j]))
                ev_regions.append((i, s, e))

    maes, mses = [], []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        ae = ExtremeAutoencoder(length=128, latent=16).to(device)
        opt = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
        ds = TensorDataset(torch.from_numpy(tr_arr.astype(np.float32)))
        loader = DataLoader(ds, batch_size=min(64, len(ds)), shuffle=True)
        for _ in range(30):
            ae.train()
            for (xb,) in loader:
                xb = xb.to(device)
                rec = ae(xb)
                loss = F.mse_loss(rec, xb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        ae.eval()
        with torch.no_grad():
            rec_te = ae(torch.from_numpy(real_test_norm.astype(np.float32)).to(device)).cpu().numpy()
        reg_mse, reg_mae = [], []
        for i, s, e in ev_regions:
            diff = rec_te[i, s : e + 1] - real_test_norm[i, s : e + 1]
            reg_mse.append(float(np.mean(diff ** 2)))
            reg_mae.append(float(np.mean(np.abs(diff))))
        mses.append(float(np.mean(reg_mse)))
        maes.append(float(np.mean(reg_mae)))

    return {
        "ERecon-MSE": float(np.mean(mses)),
        "ERecon-MSE-std": float(np.std(mses)),
        "ERecon-MAE": float(np.mean(maes)),
        "ERecon-MAE-std": float(np.std(maes)),
        "n_train_seq": int(len(tr_arr)),
        "n_test_events": int(len(ev_regions)),
    }


# ---------------------------------------------------------------------------
# 2. Load or Sample Test Arrays for All 3 Real Datasets x 2 Hosts
# ---------------------------------------------------------------------------
def get_precip_verbalts_specex(device: torch.device) -> np.ndarray:
    cpath = CACHE_DIR / "precip_verbalts_specex.npy"
    if cpath.exists():
        return np.load(cpath).astype(np.float32)

    ddir = ROOT / "data" / "trace-precip"
    info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(info["mu"]), float(info["sd"])
    te_caps = [str(c) for c in np.load(ddir / "test_text_caps.npy", allow_pickle=True)]
    qf_te, qm_te = encode_qwen(te_caps, ddir / "qwen_cache_aug" / "test1k.pt", device, max_len=64)

    ckpt = torch.load(ROOT / "outputs" / "trace_verbalts_host" / "best.pt", map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], len(vocab)).to(device)
    host.load_state_dict(ckpt["model"])
    host.eval()

    kn = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    tr_meta = dict(np.load(ddir / "train_meta_gt.npz"))
    bs = compute_bin_std(tr_meta["r_gt"], device)
    kt = kn["topo"] if "topo" in kn else np.ones(len(kn["kernels_real"]), dtype=np.int64)
    plug = KernelFixLSIHPlugin(
        kernels_real=kn["kernels_real"], kernels_imag=kn["kernels_imag"], kernel_pol=kn["polarity"],
        kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug.load_state_dict(torch.load(ROOT / "outputs" / "real_kernel_fix_v1" / "precipitation_16k" / "lsih_kfix.pt", map_location=device, weights_only=False))
    plug.eval()

    arr = _ddim_sample_with_plugin(
        host, plug, qf_te, qm_te, device, is_qwen_host=False, caps=te_caps, vocab=vocab,
        tau_ext=0.35, t_ext=2, t_sub=1, sub_scale=1.0, temp_k=1.0, gain_scale=1.30,
        is_determin=True, seed=0, mainlobe=False,
    )
    raw = np.maximum(arr * sd + mu, 0.0)
    arr_norm = ((raw - mu) / sd).astype(np.float32)
    np.save(cpath, arr_norm)
    return arr_norm


def get_t2s_real_pair(key: str, data_dir: Path, cache_dir: Path, knpz_path: Path, is_precip: bool, wc: dict, tau: float, device: torch.device):
    h_path = CACHE_DIR / f"{key}_t2s_host.npy"
    s_path = CACHE_DIR / f"{key}_t2s_specex.npy"
    if h_path.exists() and s_path.exists():
        return np.load(h_path).astype(np.float32), np.load(s_path).astype(np.float32)

    info = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(info["mu"]), float(info["sd"])
    te_caps = [str(c) for c in np.load(data_dir / "test_text_caps.npy", allow_pickle=True)]
    c_te, max_len = ("test1k.pt", 64) if is_precip else ("test.pt", 48)
    qf_te, qm_te = encode_qwen(te_caps, cache_dir / c_te, device, max_len=max_len)
    emb_te = pool_qwen(qf_te, qm_te)

    sdir = ROOT / "outputs" / "t2s_real" / key
    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(sdir / "lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    dckpt = torch.load(sdir / "best_dit.pt", map_location=device, weights_only=False)
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(dckpt["model"])
    host.eval()

    knpz = np.load(knpz_path)
    tr_meta = dict(np.load(data_dir / "train_meta_gt.npz"))
    bs = compute_bin_std(tr_meta["r_gt"], device)
    kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)
    plug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug.load_state_dict(torch.load(sdir / "lsih_kfix_t2s_ft.pt", map_location=device, weights_only=False))
    plug.eval()

    cs = float(wc["cfg_scale"])
    v0 = sample_t2s_v0(host, ae, emb_te, device, steps=50, cfg_scale=cs, seed=0)
    sp, _ = sample_t2s_precip_aligned(
        host, ae, plug, emb_te, qf_te, qm_te, device,
        wc["t_on"], wc["gate_space"], wc["lam"], wc["k_scale"],
        cfg_scale=cs, kappa_g=wc["kappa_g"], tau_ext=tau, seed=0,
    )
    if wc.get("clip_zero", True):
        sp_raw = np.maximum(sp * sd + mu, 0.0)
        sp = ((sp_raw - mu) / sd).astype(np.float32)
    np.save(h_path, v0.astype(np.float32))
    np.save(s_path, sp.astype(np.float32))
    return v0.astype(np.float32), sp.astype(np.float32)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    ft_cfg = json.loads((ROOT / "outputs" / "t2s_real" / "ft_val_tuned_results.json").read_text(encoding="utf-8"))

    datasets = [
        ("Traffic-18k", "traffic_18k", ROOT / "data" / "traffic-18k", ROOT / "data" / "traffic-18k" / "qwen_cache", ROOT / "outputs" / "traffic18k_kernels" / "unit_kernels_15x9.npz", False, 0.25),
        ("Precipitation-16k", "precipitation_16k", ROOT / "data" / "trace-precip", ROOT / "data" / "trace-precip" / "qwen_cache_aug", ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz", True, 0.35),
        ("HH-POWER-16k", "hh_power_16k", ROOT / "data" / "hh-power-16k", ROOT / "data" / "hh-power-16k" / "qwen_cache", ROOT / "outputs" / "hh_power_kernels" / "unit_kernels_15x9.npz", False, 0.25),
    ]

    results = {}
    for disp_name, key, ddir, cdir, knpz, is_p, tau in datasets:
        info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
        mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
        thr_norm = (thr - mu) / sd
        te_norm = np.squeeze(np.load(ddir / "test_ts.npy")).astype(np.float32)
        te_meta = dict(np.load(ddir / "test_meta_gt.npz"))

        if key == "traffic_18k":
            v_host = np.squeeze(np.load(ROOT / "outputs" / "traffic18k_verbalts_host" / "gen_test.npy")).astype(np.float32)
            v_spec = np.squeeze(np.load(ROOT / "outputs" / "traffic18k_kfix" / "gen_test_winner.npy")).astype(np.float32)
        elif key == "hh_power_16k":
            v_host = np.squeeze(np.load(ROOT / "outputs" / "hh_power_verbalts_host" / "gen_test.npy")).astype(np.float32)
            v_spec = np.squeeze(np.load(ROOT / "outputs" / "hh_power_kfix" / "gen_test_winner.npy")).astype(np.float32)
        else:
            v_host = np.squeeze(np.load(ROOT / "outputs" / "trace_verbalts_host" / "gen_test.npy")).astype(np.float32)
            v_spec = get_precip_verbalts_specex(device)

        t_host, t_spec = get_t2s_real_pair(key, ddir, cdir, knpz, is_p, ft_cfg[key]["winner_cfg"], tau, device)

        arms = {
            "VerbalTS_Host": v_host,
            "VerbalTS_SpecEX": v_spec,
            "T2S_Host": t_host,
            "T2S_SpecEX": t_spec,
        }
        ds_res = {}
        print(f"\n=== {disp_name} (thr={thr}, thr_norm={thr_norm:.3f}) ===", flush=True)
        for arm_name, arr in arms.items():
            ep = eval_epred(arr, te_norm, thr_norm, device)
            er = eval_erecon(arr, te_norm, te_meta, thr_norm, device)
            ds_res[arm_name] = {**ep, **er}
            print(
                f"  [{arm_name:15s}] EPred-MAE={ep['EPred-MAE']:.4f} MSE={ep['EPred-MSE']:.4f} "
                f"| ERecon-MSE={er['ERecon-MSE']:.4f} MAE={er['ERecon-MAE']:.4f}",
                flush=True,
            )
        results[disp_name] = ds_res

    out_json = OUT_DIR / "tstr_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
