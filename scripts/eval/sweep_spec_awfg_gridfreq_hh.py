"""Quick diagnostic sweep on local GPU (seed=0):
1. Grid-Freq VerbalTS + SpecEX (Host-Co-Adapted): sweep gain_scale in {0.6, 0.8, 1.0, 1.2} x mainlobe in {False, True}
2. HH-Power & Grid-Freq T2S + SpecEX: test enabling latent_z AWFG (lam=1.0, k_scale in {5, 20, 100}, t_on in {12, 20, 30})
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
for p in (
    str(T2S_DIR),
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
    str(ROOT / "scripts" / "kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from run_gridfreq_pipeline import eval_bipolar_metrics
from run_real_3seed_eval import METRICS, eval_nonneg, train_evaluators
from run_real_wo_freeze_3seed import sample_real_wo_freeze
from run_t2s_real_all import pool_qwen
from run_transport_lsih_unified import add_transport_regime
from test_t2s_precip_latent_awfg import sample_t2s_precip_aligned
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj
from train_verbalts_qwen_host import SynthEXVerbalTSQwen


def fmt(tag: str, r: dict) -> str:
    return (
        f"  [{tag:28s}] CTTP={r['CTTP']:.2f} | J={r['J-FTSD']:.3f} | "
        f"ACCR={r['ACCR-All']:.4f} | Ext={r['Ext-Hit']:.3f} | Seg={r['Seg-Acc']:.3f} | Amp={r['Amp-MAE']:.4f}"
    )


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ==================== 1. Grid-Freq (VerbalTS + T2S) ====================
    print("\n================ 1. Grid-Freq Sweep (seed=0) ================", flush=True)
    ddir = ROOT / "data/grid-freq-16k"
    info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
    tr_x = np.load(ddir / "train_ts.npy").astype(np.float32)
    te_x = np.load(ddir / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(ddir / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(ddir / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_transport_regime(dict(np.load(ddir / "train_meta_gt.npz")))
    te_meta = dict(np.load(ddir / "test_meta_gt.npz"))
    qc_te = torch.load(ddir / "qwen_cache/test.pt", map_location="cpu", weights_only=False)
    qf_te, qm_te = qc_te["feats"], qc_te["masks"]
    emb_te = pool_qwen(qf_te, qm_te)

    cttp, attr, _ets, mu_j, cov_j, te_txt, te_ids, te_m, te_gt = train_evaluators(
        tr_x, tr_caps, te_caps, tr_meta, te_meta, device
    )

    def eval_gf(arr):
        r = eval_bipolar_metrics(arr, te_x[:, :, 0], te_meta, te_gt, cttp, attr, te_ids, te_m, mu, sd, thr, device)
        return {m: float(r[m]) for m in METRICS}

    knpz = np.load(ROOT / "outputs/gridfreq16k_kernels/unit_kernels_15x9.npz")
    bs = compute_bin_std(tr_meta["r_gt"], device)
    kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)

    # VerbalTS sweep
    hckpt = torch.load(ROOT / "outputs/gridfreq16k_verbalts_host/best.pt", map_location=device, weights_only=False)
    vhost = SynthEXVerbalTSQwen(hckpt["diff_cfg"], hckpt["cond_cfg"], qwen_dim=hckpt.get("qwen_dim", 1024)).to(device)
    vhost.load_state_dict(hckpt["model"]); vhost.eval()
    vplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    vplug.load_state_dict(torch.load(ROOT / "outputs/gridfreq16k_kfix/lsih_kfix.pt", map_location=device, weights_only=False)); vplug.eval()

    print("-- Grid-Freq VerbalTS (Host-Co-Adapted, gs in 0.3..0.6) --", flush=True)
    for gs in (0.3, 0.4, 0.5, 0.6):
        arr = sample_real_wo_freeze(
            vhost, vplug, qf_te, qm_te, device,
            is_qwen_host=True, caps=None, vocab=None,
            tau_ext=0.35, t_ext=2, t_sub=1, sub_scale=1.0, temp_k=1.0, gain_scale=gs,
            is_determin=False, t_ca=20, seed=0, mainlobe=False,
        )
        print(fmt(f"V ml=0 gs={gs:.1f}", eval_gf(arr)), flush=True)

    # T2S Grid-Freq latent_z AWFG sweep
    tdir = ROOT / "outputs/t2s_real/grid_freq_16k"
    tcfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(tcfg).to(device)
    ae.load_state_dict(torch.load(tdir / "lavae.pt", map_location=device, weights_only=False)); ae.eval()
    dckpt = torch.load(tdir / "best_dit.pt", map_location=device, weights_only=False)
    thost = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    thost.load_state_dict(dckpt["model"]); thost.eval()
    tplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    tplug.load_state_dict(torch.load(tdir / "lsih_kfix_t2s_ft.pt", map_location=device, weights_only=False)); tplug.eval()

    print("-- Grid-Freq T2S (latent_z AWFG) --", flush=True)
    for t_on, gsp, lam, ks, kg in [
        (12, "none", 0.0, 1.0, 1.0),
        (12, "latent_z", 1.0, 5.0, 1.0),
        (20, "latent_z", 1.0, 5.0, 1.0),
        (20, "latent_z", 1.0, 20.0, 1.0),
        (30, "latent_z", 1.0, 5.0, 1.0),
    ]:
        arr, _ = sample_t2s_precip_aligned(
            thost, ae, tplug, emb_te, qf_te, qm_te, device,
            t_on, gsp, lam, ks, cfg_scale=1.0, kappa_g=kg, tau_ext=0.25, seed=0, use_mainlobe=False,
        )
        print(fmt(f"T2S t={t_on} {gsp[:3]} k={ks:g}", eval_gf(arr)), flush=True)

    # ==================== 2. HH-Power T2S latent_z AWFG sweep ====================
    print("\n================ 2. HH-Power T2S Sweep (seed=0) ================", flush=True)
    ddir = ROOT / "data/hh-power-16k"
    info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
    tr_x = np.load(ddir / "train_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(ddir / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(ddir / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_transport_regime(dict(np.load(ddir / "train_meta_gt.npz")))
    te_meta = dict(np.load(ddir / "test_meta_gt.npz"))
    qc_te = torch.load(ddir / "qwen_cache/test.pt", map_location="cpu", weights_only=False)
    qf_te, qm_te = qc_te["feats"], qc_te["masks"]
    emb_te = pool_qwen(qf_te, qm_te)

    cttp, attr, _ets, mu_j, cov_j, te_txt, te_ids, te_m, te_gt = train_evaluators(
        tr_x, tr_caps, te_caps, tr_meta, te_meta, device
    )
    knpz = np.load(ROOT / "outputs/hh_power_kernels/unit_kernels_15x9.npz")
    bs = compute_bin_std(tr_meta["r_gt"], device)
    kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)

    tdir = ROOT / "outputs/t2s_real/hh_power_16k"
    ae = T2SVQVAE(tcfg).to(device)
    ae.load_state_dict(torch.load(tdir / "lavae.pt", map_location=device, weights_only=False)); ae.eval()
    dckpt = torch.load(tdir / "best_dit.pt", map_location=device, weights_only=False)
    thost = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    thost.load_state_dict(dckpt["model"]); thost.eval()
    tplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    tplug.load_state_dict(torch.load(tdir / "lsih_kfix_t2s.pt", map_location=device, weights_only=False)); tplug.eval()

    for t_on, gsp, lam, ks, kg in [
        (12, "none", 0.0, 1.0, 1.3),
        (12, "latent_z", 1.0, 5.0, 1.3),
        (20, "latent_z", 1.0, 5.0, 1.3),
        (20, "latent_z", 1.0, 20.0, 1.3),
        (30, "latent_z", 1.0, 5.0, 1.3),
    ]:
        arr, _ = sample_t2s_precip_aligned(
            thost, ae, tplug, emb_te, qf_te, qm_te, device,
            t_on, gsp, lam, ks, cfg_scale=1.0, kappa_g=kg, tau_ext=0.25, seed=0, use_mainlobe=True,
        )
        r = eval_nonneg(arr, te_meta, te_gt, _ets, attr, mu_j, cov_j, te_txt, mu, sd, thr, True, device)
        print(fmt(f"T2S t={t_on} {gsp[:3]} k={ks:g}", r), flush=True)


if __name__ == "__main__":
    main()
