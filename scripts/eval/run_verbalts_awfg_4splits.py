"""Run VerbalTS-Qwen3 AWFG ablation on Synth-EX test_id and test_morph_sub (seed=0)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(ROOT / "src"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from sweep_feedback_and_tca import DATA, OUT, QWEN_CACHE, eval_arr, sample_verbalts_sweep, short_line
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
    vhost.load_state_dict(vckpt["model"])
    vhost.eval()

    vplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    vplug.load_state_dict(torch.load(ROOT / "outputs" / "lsih_kernel_fix" / "lsih_kfix.pt", map_location=device, weights_only=False))

    cfgs = [("t20_fixed_1.0", 20, "fixed", 1.0), ("t12_awfg_0.85", 12, "awfg", 0.85), ("t20_awfg_0.6", 20, "awfg", 0.6)]
    out_res = {}
    for sp in ("test_id", "test_morph_sub"):
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        v0_arr = np.load(ROOT / "outputs" / "verbalts_qwen_host" / f"gen_{sp}.npy").astype(np.float32)
        r_v0 = eval_arr(v0_arr, sp, device)
        print(f"\n-- VerbalTS [{sp}] --", flush=True)
        print(short_line("Host", r_v0), flush=True)
        out_res[sp] = {"Host": r_v0}
        for tag, t_ca, mode, val in cfgs:
            arr = sample_verbalts_sweep(vhost, vplug, q_sp["feats"], q_sp["masks"], device, t_ca, mode, val, mainlobe=True, seed=0)
            r = eval_arr(arr, sp, device)
            out_res[sp][tag] = r
            print(short_line(tag, r), flush=True)

    (OUT / "verbalts_id_morph.json").write_text(json.dumps(out_res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'verbalts_id_morph.json'}", flush=True)


if __name__ == "__main__":
    main()
