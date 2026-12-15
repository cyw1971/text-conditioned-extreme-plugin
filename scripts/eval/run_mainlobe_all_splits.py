"""Evaluate mainlobe_1.0 (polarity-consistent unipolar event delta) across ALL 4 Synth-EX splits
on both VerbalTS-Qwen3 (Diffusion) and T2S-Qwen3 2x fb_1.0 (Flow Matching), strict seed=0.

Saves waveforms (.npy) and exact metrics JSON to outputs/mainlobe_all_splits/.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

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

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_synthex import eval_accr, eval_cttp_and_jftsd
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_synthex_unified_both import eval_arr, fmt
from test_pulse_envelope_comp import sample_env_comp
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen
from train_t2s_synthex import RectifiedFlow, T2SVQVAE, T2SWithQwenProj

OUT = ROOT / "outputs" / "mainlobe_all_splits"
DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")


@torch.no_grad()
def sample_t2s_mainlobe(
    host: T2SWithQwenProj,
    ae: T2SVQVAE,
    plugin: KernelFixLSIHPlugin,
    pooled_emb: torch.Tensor,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    steps: int,
    cfg_scale: float,
    t_ca: int,
    device: torch.device,
    alpha_fb: float = 1.0,
    mainlobe: bool = True,
    seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    rf = RectifiedFlow()
    host.eval()
    ae.eval()
    plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = 0.35
    plugin.tau_sub = 0.35
    win = make_hann(device)
    gens = []

    for i in range(0, len(pooled_emb), 128):
        eb = pooled_emb[i : i + 128].to(device)
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = eb.shape[0]
        z_t = torch.randn((B, 64, 30), device=device)
        E_prev = None
        x_final = None

        for j in range(steps):
            t_rf = j / float(steps)
            t_step_int = int(round((1.0 - t_rf) * steps))
            t_vec = torch.full((B,), t_rf, device=device)
            t_idx = torch.full((B,), min(t_step_int, steps - 1), device=device, dtype=torch.long)

            v_uncond = host(z_t, t_vec, None)
            v_cond = host(z_t, t_vec, eb)
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
            v_step = v

            if t_step_int <= t_ca:
                z1_hat = z_t + (1.0 - t_rf) * v
                x0_hat, _ = ae.decoder(z1_hat, length=128)
                if x0_hat.ndim == 1:
                    x0_hat = x0_hat.unsqueeze(0)
                S_bg = stft_1d(x0_hat, win)

                out = plugin(x0_hat, t_idx, qf, qm)
                ip = out["intent_pred"]
                smasks = ip["seg_frame_masks"]
                rp = ip["regime_probs"]
                is_ext_seg = (rp[:, :, 2] >= 0.35).float() * ip["active_prob"]
                is_sub_seg = ((rp[:, :, 1] >= 0.35) & (rp[:, :, 2] < 0.35)).float() * ip["active_prob"]
                ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                g_b = ip["g_txt_prob"].view(B, 1)

                lock_mask = torch.maximum(
                    (ext_f >= 0.3).float() * float(t_step_int <= 4),
                    (sub_f >= 0.3).float() * float(t_step_int <= 1),
                ).unsqueeze(1)
                M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)

                E_cur = out["Y_ev"]
                E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                Y_full = torch.complex(
                    torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                    zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                )
                x0_tilde = istft_1d(Y_full, win)
                if mainlobe:
                    delta = x0_tilde - x0_hat
                    idx_pk = delta.abs().argmax(dim=1, keepdim=True)
                    pk_val = delta.gather(1, idx_pk)
                    sgn = torch.where(pk_val >= 0, torch.ones_like(pk_val), -torch.ones_like(pk_val))
                    x0_tilde = x0_hat + sgn * torch.clamp(sgn * delta, min=0.0)
                E_prev = Y_ev
                x_final = x0_tilde

                if alpha_fb > 0.0 and (1.0 - t_rf) > 1e-3:
                    z1_tilde, _ = ae.encoder(x0_tilde)
                    v_eff = (z1_tilde - z_t) / max(1.0 - t_rf, 1e-3)
                    v_step = (1.0 - alpha_fb) * v + alpha_fb * v_eff

            z_t = rf.euler(z_t, v_step, 1.0 / steps)

        if x_final is None:
            x_final, _ = ae.decoder(z_t, length=128)
            if x_final.ndim == 1:
                x_final = x_final.unsqueeze(0)
        gens.append(x_final.cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    results: dict = {"verbalts": {}, "t2s": {}}

    # 1. VerbalTS-Qwen3
    print("\n================ 1. VERBALTS-QWEN3 (mainlobe_1.0, 4 splits) ================", flush=True)
    vckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    vhost = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"])
    vhost.load_state_dict(vckpt["model"])
    vhost.eval()
    vplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    vplug.load_state_dict(torch.load(ROOT / "outputs" / "lsih_kernel_fix" / "lsih_kfix.pt", map_location=device, weights_only=False))

    vdir = OUT / "verbalts"
    vdir.mkdir(parents=True, exist_ok=True)
    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        v0_arr = np.load(ROOT / "outputs" / "verbalts_qwen_host" / f"gen_{sp}.npy").astype(np.float32)
        base_arr = np.load(ROOT / "outputs" / "synthex_unified_both" / "verbalts" / f"gen_{sp}_diff_lock_4_1.npy").astype(np.float32)
        ml_arr = sample_env_comp(vhost, vplug, q_sp["feats"], q_sp["masks"], device, env_mode="mainlobe_1.0", seed=0)
        np.save(vdir / f"gen_{sp}_mainlobe_1.0.npy", ml_arr)

        r_v0 = eval_arr(v0_arr, sp, device)
        r_bs = eval_arr(base_arr, sp, device)
        r_ml = eval_arr(ml_arr, sp, device)
        print(f"\n-- VerbalTS [{sp}] --", flush=True)
        print(fmt("V0", r_v0), flush=True)
        print(fmt("baseline_4_1", r_bs, r_v0), flush=True)
        print(fmt("mainlobe_1.0", r_ml, r_v0), flush=True)
        results["verbalts"][sp] = {"V0": r_v0, "baseline_4_1": r_bs, "mainlobe_1.0": r_ml}

    # 2. T2S-Qwen3 (2x, fb_1.0)
    print("\n================ 2. T2S-QWEN3 2x fb_1.0 (mainlobe_1.0, 4 splits) ================", flush=True)
    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(ROOT / "outputs" / "t2s_qwen_host" / "lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    dckpt = torch.load(ROOT / "outputs" / "t2s_qwen_host" / "best_dit.pt", map_location=device, weights_only=False)
    thost = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    thost.load_state_dict(dckpt["model"])
    thost.eval()
    steps = int(dckpt.get("steps", 50))
    cfg_scale = float(dckpt.get("cfg_scale", 3.0))

    tplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    tplug_pt = ROOT / "outputs" / "t2s_kfix_2x" / "lsih_kfix_t2s_2x.pt"
    if not tplug_pt.is_file():
        tplug_pt = ROOT / "outputs" / "synthex_unified_both" / "t2s" / "lsih_kfix_t2s.pt"
    print(f"Using T2S plugin: {tplug_pt}", flush=True)
    tplug.load_state_dict(torch.load(tplug_pt, map_location=device, weights_only=False))

    tdir = OUT / "t2s"
    tdir.mkdir(parents=True, exist_ok=True)
    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        v0_arr = np.load(ROOT / "outputs" / "t2s_qwen_host" / f"gen_{sp}.npy").astype(np.float32)
        pooled = (q_sp["feats"] * q_sp["masks"].unsqueeze(-1)).sum(dim=1) / q_sp["masks"].sum(dim=1, keepdim=True).clamp_min(1.0)
        bs_arr = sample_t2s_mainlobe(thost, ae, tplug, pooled, q_sp["feats"], q_sp["masks"], steps, cfg_scale, 20, device, alpha_fb=1.0, mainlobe=False, seed=0)
        ml_arr = sample_t2s_mainlobe(thost, ae, tplug, pooled, q_sp["feats"], q_sp["masks"], steps, cfg_scale, 20, device, alpha_fb=1.0, mainlobe=True, seed=0)
        np.save(tdir / f"gen_{sp}_mainlobe_1.0.npy", ml_arr)

        r_v0 = eval_arr(v0_arr, sp, device)
        r_bs = eval_arr(bs_arr, sp, device)
        r_ml = eval_arr(ml_arr, sp, device)
        print(f"\n-- T2S [{sp}] --", flush=True)
        print(fmt("V0", r_v0), flush=True)
        print(fmt("fb1.0_base", r_bs, r_v0), flush=True)
        print(fmt("fb1.0_mainlobe", r_ml, r_v0), flush=True)
        results["t2s"][sp] = {"V0": r_v0, "fb1.0_base": r_bs, "fb1.0_mainlobe": r_ml}

    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
