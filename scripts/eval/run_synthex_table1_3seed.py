"""3-seed (seeds=[0, 7, 42]) SynthExt Table 1 completion:
  - T2S (base)
  - T2S + SpecEX (diff_lock_4_1, host-governed f<=1)
  - VerbalTS + SIST (TopK-SAE + 9-class CLF)
across all 4 splits (test_id, test_extreme, test_morph_sub, test_cf).
Uses the exact same eval_arr + compute_extrinsic_physics as synthex_ablation_3seed.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
for p in (
    str(T2S_DIR),
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_tcep_bench_v1 import compute_extrinsic_physics
from model.backbone.rectified_flow import RectifiedFlow
from model.pretrained.vqvae import vqvae as T2SVQVAE
from run_sist_baseline_synthex import (
    SegLatentClassifier,
    TopKSparseAutoencoder,
    collect_activations,
    sample_with_sist,
)
from run_synthex_unified_both import eval_arr
from synthex.eval_models import extract_gt_targets
from test_t2s_latent_awfg import sample_t2s_aligned_awfg
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import T2SWithQwenProj
from train_verbalts_qwen_host import SynthEXVerbalTSQwen

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT_JSON = ROOT / "outputs" / "synthex_table1_3seed.json"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")
SEEDS = [0, 7, 42]
METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Extreme-Hit", "ACCR-Seg", "Amp-MAE")


@torch.no_grad()
def sample_t2s_base(thost, ae, pooled_all, device, steps: int = 50, cfg_scale: float = 3.0, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    thost.eval(); ae.eval()
    rf = RectifiedFlow()
    gens = []
    for i in range(0, len(pooled_all), 128):
        pb = pooled_all[i : i + 128].to(device)
        B = pb.shape[0]
        z_t = torch.randn((B, 64, 30), device=device)
        for s_idx in range(steps):
            t_val = torch.full((B,), s_idx / float(steps), device=device)
            v_c = thost(z_t, t_val, pb)
            v_u = thost(z_t, t_val, None)
            v = v_u + cfg_scale * (v_c - v_u)
            z_t = rf.euler(z_t, v, 1.0 / steps)
        x_dec = ae.decoder(z_t, length=128)
        if isinstance(x_dec, tuple):
            x_dec = x_dec[0]
        if x_dec.ndim == 3:
            x_dec = x_dec[:, 0, :]
        elif x_dec.ndim == 1:
            x_dec = x_dec.unsqueeze(0)
        gens.append(x_dec.cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def eval_one(arr: np.ndarray, sp: str, gt_sp: np.ndarray, meta_sp: dict, device: torch.device) -> dict:
    r = eval_arr(arr, sp, device)
    ex = compute_extrinsic_physics(arr, gt_sp, meta_sp)
    r["Amp-MAE"] = float(ex["Amp-MAE"])
    return {m: float(r[m]) for m in METRICS}


def summarize(per_seed: list[dict]) -> dict:
    return {
        "per_seed": per_seed,
        "mean": {m: float(np.mean([d[m] for d in per_seed])) for m in METRICS},
        "std": {m: float(np.std([d[m] for d in per_seed], ddof=0)) for m in METRICS},
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    out = {}

    # 1. T2S & T2S + SpecEX (3 seeds)
    print("\n=== 1. T2S & T2S + SpecEX (3 seeds) ===", flush=True)
    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(ROOT / "outputs/t2s_qwen_host/lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    dckpt = torch.load(ROOT / "outputs/t2s_qwen_host/best_dit.pt", map_location=device, weights_only=False)
    thost = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    thost.load_state_dict(dckpt["model"])
    thost.eval()
    steps = int(dckpt.get("steps", 50))
    cfg_scale = float(dckpt.get("cfg_scale", 3.0))

    knpz = np.load(ROOT / "outputs/spectral_kernels/unit_kernels_15x9.npz")
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    tplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"],
        kernel_pol=knpz["polarity"], kernel_topo=knpz["topo"],
        bin_std=compute_bin_std(tr_meta["r_gt"], device),
        txt_in_dim=1024, d_model=64, n_steps=steps, mode="segment", n_segments=3,
    ).to(device)
    tplug.load_state_dict(torch.load(ROOT / "outputs/t2s_kfix_2x/lsih_kfix_t2s_2x.pt", map_location=device, weights_only=False))
    tplug.eval()

    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        sp_pooled = (q_sp["feats"] * q_sp["masks"].unsqueeze(-1)).sum(dim=1) / q_sp["masks"].sum(dim=1, keepdim=True).clamp_min(1.0)
        gt_sp = np.squeeze(np.load(DATA / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        t0_seeds, ts_seeds = [], []
        for s in SEEDS:
            a0 = sample_t2s_base(thost, ae, sp_pooled, device, steps=steps, cfg_scale=cfg_scale, seed=s)
            a1, _ = sample_t2s_aligned_awfg(thost, ae, tplug, sp_pooled, q_sp["feats"], q_sp["masks"], steps, cfg_scale, 30, device, "latent_z", 1.0, 5.0, seed=s)
            t0_seeds.append(eval_one(a0, sp, gt_sp, meta_sp, device))
            ts_seeds.append(eval_one(a1, sp, gt_sp, meta_sp, device))
        out.setdefault(sp, {})["t2s"] = summarize(t0_seeds)
        out[sp]["t2s_specex"] = summarize(ts_seeds)
        for tag in ("t2s", "t2s_specex"):
            m, sd = out[sp][tag]["mean"], out[sp][tag]["std"]
            print(f"  [{sp:14s} {tag:10s}] CTTP={m['CTTP']:.2f}±{sd['CTTP']:.2f} | J={m['J-FTSD']:.3f}±{sd['J-FTSD']:.3f} | ACCR={m['ACCR-All']:.4f}±{sd['ACCR-All']:.4f} | Ext={m['Extreme-Hit']:.3f}±{sd['Extreme-Hit']:.3f} | Seg={m['ACCR-Seg']:.3f}±{sd['ACCR-Seg']:.3f} | Amp={m['Amp-MAE']:.3f}±{sd['Amp-MAE']:.3f}", flush=True)
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 2. VerbalTS + SIST (3 seeds)
    print("\n=== 2. VerbalTS + SIST (3 seeds) ===", flush=True)
    vckpt = torch.load(ROOT / "outputs/verbalts_qwen_host/best.pt", map_location=device, weights_only=False)
    vhost = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"]).to(device)
    vhost.load_state_dict(vckpt["model"])
    vhost.eval()

    tr_x = np.squeeze(np.load(DATA / "train_ts.npy")).astype(np.float32)
    va_x = np.squeeze(np.load(DATA / "val_ts.npy")).astype(np.float32)
    va_meta = dict(np.load(DATA / "val_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    q_va = torch.load(QWEN_CACHE / "val.pt", map_location="cpu", weights_only=False)

    torch.manual_seed(0)
    tr_h, tr_idx = collect_activations(vhost, tr_x, q_tr["feats"], q_tr["masks"], device, n_samples=4000, t_lo=4, t_hi=25)
    va_h, va_idx = collect_activations(vhost, va_x, q_va["feats"], q_va["masks"], device, n_samples=1000, t_lo=4, t_hi=25)
    C = tr_h.shape[-1]
    sae = TopKSparseAutoencoder(in_dim=C, latent_dim=256, k=32).to(device)
    with torch.no_grad():
        flat_tr = tr_h.reshape(-1, C)
        sae.mu_h.copy_(flat_tr.mean(0).to(device))
        sae.sigma_h.copy_(flat_tr.std(0).clamp_min(1e-4).to(device))
    opt_s = torch.optim.AdamW(sae.parameters(), lr=1e-3)
    for _ in range(1, 16):
        sae.train()
        for (hb,) in DataLoader(TensorDataset(tr_h), batch_size=256, shuffle=True):
            hb = hb.to(device)
            hr, _ = sae(hb)
            loss = F.mse_loss(hr, hb)
            opt_s.zero_grad(set_to_none=True); loss.backward(); opt_s.step()
            with torch.no_grad():
                sae.W_dec.div_(sae.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    sae.eval()
    clf = SegLatentClassifier(latent_dim=256, hidden=128).to(device)
    clf.load_state_dict(torch.load(ROOT / "outputs/sist_vs_ours_verbalts/sist_clf.pt", map_location=device, weights_only=False))
    clf.eval()

    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gt_sp = np.squeeze(np.load(DATA / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        sist_seeds = []
        for s in SEEDS:
            arr = sample_with_sist(vhost, sae, clf, q_sp["feats"], q_sp["masks"], meta_sp, eta=5.0, steer_k=32, max_step=0.5, device=device, seed=s)
            sist_seeds.append(eval_one(arr, sp, gt_sp, meta_sp, device))
        out[sp]["verbalts_sist"] = summarize(sist_seeds)
        m, sd = out[sp]["verbalts_sist"]["mean"], out[sp]["verbalts_sist"]["std"]
        print(f"  [{sp:14s} sist      ] CTTP={m['CTTP']:.2f}±{sd['CTTP']:.2f} | J={m['J-FTSD']:.3f}±{sd['J-FTSD']:.3f} | ACCR={m['ACCR-All']:.4f}±{sd['ACCR-All']:.4f} | Ext={m['Extreme-Hit']:.3f}±{sd['Extreme-Hit']:.3f} | Seg={m['ACCR-Seg']:.3f}±{sd['ACCR-Seg']:.3f} | Amp={m['Amp-MAE']:.3f}±{sd['Amp-MAE']:.3f}", flush=True)
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nSaved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
