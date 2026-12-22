"""3-seed (seeds=[0, 7, 42]) evaluation of T2S and T2S + SpecEX on all 4 SynthExt splits."""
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
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_tcep_bench_v1 import compute_extrinsic_physics
from run_synthex_unified_both import eval_arr
from test_t2s_latent_awfg import sample_t2s_aligned_awfg
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj, load_pooled_qwen, sample_t2s_rf

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT_JSON = ROOT / "outputs" / "synthex_t2s_3seed.json"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")
SEEDS = [0, 7, 42]
METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Extreme-Hit", "ACCR-Seg", "Amp-MAE")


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
        txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    tplug.load_state_dict(torch.load(ROOT / "outputs/t2s_kfix_2x/lsih_kfix_t2s_2x.pt", map_location=device, weights_only=False))
    tplug.eval()

    out = {}
    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        sp_pooled = load_pooled_qwen(sp)
        gt_sp = np.squeeze(np.load(DATA / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        t0_seeds, ts_seeds = [], []
        for s in SEEDS:
            a0 = sample_t2s_rf(thost, ae, sp_pooled, steps, cfg_scale, device, seed=s)
            a1, _ = sample_t2s_aligned_awfg(thost, ae, tplug, sp_pooled, q_sp["feats"], q_sp["masks"], steps, cfg_scale, 30, device, "latent_z", 1.0, 5.0, seed=s)
            t0_seeds.append(eval_one(a0, sp, gt_sp, meta_sp, device))
            ts_seeds.append(eval_one(a1, sp, gt_sp, meta_sp, device))
        out[sp] = {"t2s": summarize(t0_seeds), "t2s_specex": summarize(ts_seeds)}
        for tag in ("t2s", "t2s_specex"):
            m, sd = out[sp][tag]["mean"], out[sp][tag]["std"]
            print(
                f"[{sp:14s} {tag:10s}] CTTP={m['CTTP']:.2f}±{sd['CTTP']:.2f} | "
                f"J={m['J-FTSD']:.3f}±{sd['J-FTSD']:.3f} | "
                f"ACCR={m['ACCR-All']:.4f}±{sd['ACCR-All']:.4f} | "
                f"Ext={m['Extreme-Hit']:.3f}±{sd['Extreme-Hit']:.3f} | "
                f"Seg={m['ACCR-Seg']:.3f}±{sd['ACCR-Seg']:.3f} | "
                f"Amp={m['Amp-MAE']:.3f}±{sd['Amp-MAE']:.3f}",
                flush=True,
            )
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
