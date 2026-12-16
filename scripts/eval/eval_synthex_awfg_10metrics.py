"""Item 2: Unified 10-column TCEP-Bench v1.0 evaluation of VerbalTS-Qwen3 MainLobe+AWFG across all 4 Synth-EX splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_synthex import eval_accr, eval_cttp_and_jftsd
from eval_tcep_bench_v1 import acf_vec, compute_extrinsic_physics
from sweep_feedback_and_tca import DATA, OUT, QWEN_CACHE, sample_verbalts_sweep
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    vckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    vhost = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"])
    vhost.load_state_dict(vckpt["model"]); vhost.to(device); vhost.eval()

    vplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    vplug.load_state_dict(torch.load(ROOT / "outputs" / "lsih_kernel_fix" / "lsih_kfix.pt", map_location=device, weights_only=False))
    vplug.eval()

    cfgs = [("t12_awfg_0.85", 12, "awfg", 0.85), ("t20_awfg_0.6", 20, "awfg", 0.6)]
    res = {}
    print("\n=== Synth-EX VerbalTS-Qwen3 MainLobe+AWFG (TCEP-Bench v1.0 10-Metric) ===", flush=True)
    for sp in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
        caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
        meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        gt_x = np.load(DATA / f"{sp}_ts.npy").astype(np.float32)[:, :, 0]
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        res[sp] = {}
        for tag, t_ca, mode, val in cfgs:
            arr = sample_verbalts_sweep(vhost, vplug, q_sp["feats"], q_sp["masks"], device, t_ca, mode, val, mainlobe=True, seed=0)
            dist = eval_cttp_and_jftsd(arr, caps, device)
            accr = eval_accr(arr, meta, device)
            ext = compute_extrinsic_physics(arr, gt_x, meta)
            row = {
                "ACF-MAE": float(np.mean(np.abs(acf_vec(arr) - acf_vec(gt_x)))),
                "FID": dist["FID"],
                "Ext-Hit": ext["Ext-Hit"],
                "Sub-Comp": ext["Sub-Comp"],
                "Delta-Sev": ext["Delta-Sev"],
                "Seg-Acc": accr["ACCR-Seg"],
                "Amp-MAE": ext["Amp-MAE"],
                "CTTP": dist["CTTP"],
                "J-FTSD": dist["J-FTSD"],
                "ACCR-All": accr["ACCR-All"],
            }
            res[sp][tag] = row
            print(f"  [{sp:14s} | {tag:13s}] ACF={row['ACF-MAE']:.4f} FID={row['FID']:.3f} Ext={row.get('Ext-Hit') or 0:.3f} Sub={row.get('Sub-Comp') or 0:.3f} dSev={row.get('Delta-Sev') or 0:+.2f} Seg={row['Seg-Acc']:.3f} Amp={row['Amp-MAE']:.3f} CTTP={row['CTTP']:.2f} J={row['J-FTSD']:.3f} ACCR={row['ACCR-All']:.4f}", flush=True)

    out_p = OUT / "verbalts_awfg_tcep_v1_all4.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
