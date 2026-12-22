"""3-seed (seeds=[0, 7, 42]) Component Ablation on SynthExt test_extreme (VerbalTS-Qwen3).

Compares:
  1. VerbalTS (base)
  2. VerbalTS + SpecEX (Full)
  3. w/o f<=1 Freeze (allows plugin to overwrite f<=1 with x0_hat instead of frozen x0_bg)
  4. w/o AWFG (disables band-decoupled locking & closed-loop multi-step write-back; applies edit only at step=0)
  5. w/o LSIH (replaces text-grounded LSIH mask & global gate with uniform M_spec=1)

Saves mean +/- std to outputs/synthex_ablation_3seed.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
for p in (str(ROOT / "src"), str(ROOT / "scripts" / "train"), str(ROOT / "scripts" / "eval"), str(ROOT / "scripts" / "archive")):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_tcep_bench_v1 import compute_extrinsic_physics
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_synthex_unified_both import eval_arr
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT_JSON = ROOT / "outputs" / "synthex_ablation_3seed.json"
SEEDS = [0, 7, 42]
METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Extreme-Hit", "ACCR-Seg", "Amp-MAE")


@torch.no_grad()
def sample_ablation(
    host: SynthEXVerbalTSQwen,
    plugin: KernelFixLSIHPlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    device: torch.device,
    variant: str,
    seed: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval(); plugin.eval()
    plugin.gain_mode = "thresh"; plugin.tau_ext = 0.35; plugin.tau_sub = 0.35
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)
    gens = []

    t_ca = 0 if variant == "wo_awfg" else 20
    t_ext = -1 if variant == "wo_awfg" else 4
    t_sub = -1 if variant == "wo_awfg" else 1

    for i in range(0, len(qf_all), 128):
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = qf.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(qf, qm)
        x = torch.randn((B, 1, 128), device=device)
        x_bg = None
        E_prev = None

        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(x, pred_noise, t)[:, 0, :]

            if variant != "host" and step <= t_ca:
                if x_bg is None:
                    x_bg = x.clone()
                pn_bg, _ = host.generator.predict_noise(x_bg, tp, attr_emb, t)
                x0_bg = ddim.predict_x0(x_bg, pn_bg, t)[:, 0, :]
                x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=False)

                out = plugin(x0_hat, t, qf, qm)
                ip = out["intent_pred"]
                smasks = ip["seg_frame_masks"]
                rp = ip["regime_probs"]
                is_ext_seg = (rp[:, :, 2] >= 0.35).float() * ip["active_prob"]
                is_sub_seg = ((rp[:, :, 1] >= 0.35) & (rp[:, :, 2] < 0.35)).float() * ip["active_prob"]
                ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                g_b = ip["g_txt_prob"].view(B, 1)
                lock_mask = torch.maximum(
                    (ext_f >= 0.3).float() * float(step <= t_ext),
                    (sub_f >= 0.3).float() * float(step <= t_sub),
                ).unsqueeze(1)
                if variant == "wo_lsih":
                    M_spec = torch.ones((B, 1, 33), device=device)
                else:
                    M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)

                base_x = x0_hat if variant == "wo_f_freeze" else x0_bg
                S_bg = stft_1d(base_x, win)
                E_cur = out["Y_ev"]
                E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                Y_full = torch.complex(
                    torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                    zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                )
                x0_hp = istft_1d(Y_full, win)
                delta = x0_hp - base_x
                idx_pk = delta.abs().argmax(dim=1, keepdim=True)
                pk_val = delta.gather(1, idx_pk)
                sgn = torch.where(pk_val >= 0, torch.ones_like(pk_val), -torch.ones_like(pk_val))
                x0_tilde = base_x + sgn * torch.clamp(sgn * delta, min=0.0)
                E_prev = Y_ev

                if step == 0:
                    x = x0_tilde.unsqueeze(1)
                    continue
                ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                x = ddim.reverse(x, eff_noise, t, noise, is_determin=False)
            else:
                x = ddim.reverse(x, pred_noise, t, noise, is_determin=False)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vckpt = torch.load(ROOT / "outputs/verbalts_qwen_host/best.pt", map_location=device, weights_only=False)
    vhost = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"]).to(device)
    vhost.load_state_dict(vckpt["model"]); vhost.eval()
    knpz = np.load(ROOT / "outputs/spectral_kernels/unit_kernels_15x9.npz")
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    vplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"],
        kernel_pol=knpz["polarity"], kernel_topo=knpz["topo"],
        bin_std=compute_bin_std(tr_meta["r_gt"], device),
        txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    vplug.load_state_dict(torch.load(ROOT / "outputs/lsih_kernel_fix/lsih_kfix.pt", map_location=device, weights_only=False))
    splits = ("test_extreme", "test_id", "test_morph_sub", "test_cf")
    variants = ["host", "full", "wo_f_freeze", "wo_awfg", "wo_lsih"]
    summary = {}
    for sp in splits:
        print(f"\n================ Ablation [{sp}] (seeds={SEEDS}) ================", flush=True)
        qc_te = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gt_sp = np.squeeze(np.load(DATA / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        sp_res = {}
        for var in variants:
            per_seed = []
            for s in SEEDS:
                arr = sample_ablation(vhost, vplug, qc_te["feats"], qc_te["masks"], device, var, s)
                r = eval_arr(arr, sp, device)
                ex = compute_extrinsic_physics(arr, gt_sp, meta_sp)
                r["Amp-MAE"] = float(ex["Amp-MAE"])
                per_seed.append({m: float(r[m]) for m in METRICS})
            mean_d = {m: float(np.mean([d[m] for d in per_seed])) for m in METRICS}
            std_d = {m: float(np.std([d[m] for d in per_seed], ddof=0)) for m in METRICS}
            sp_res[var] = {"per_seed": per_seed, "mean": mean_d, "std": std_d}
            print(
                f"  [{var:11s}] CTTP={mean_d['CTTP']:.2f}±{std_d['CTTP']:.2f} | "
                f"J={mean_d['J-FTSD']:.3f}±{std_d['J-FTSD']:.3f} | "
                f"ACCR={mean_d['ACCR-All']:.4f}±{std_d['ACCR-All']:.4f} | "
                f"Ext={mean_d['Extreme-Hit']:.3f}±{std_d['Extreme-Hit']:.3f} | "
                f"Seg={mean_d['ACCR-Seg']:.3f}±{std_d['ACCR-Seg']:.3f} | "
                f"Amp={mean_d['Amp-MAE']:.3f}±{std_d['Amp-MAE']:.3f}",
                flush=True,
            )
        summary[sp] = sp_res
        OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
