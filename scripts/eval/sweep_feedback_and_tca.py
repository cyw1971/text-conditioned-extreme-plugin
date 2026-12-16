"""Expanded sampling-loop sweep over intervention start step t_ca and feedback weight gamma
(fixed constant vs. AST-2027-inspired AWFG adaptive gating) on BOTH frozen paradigms:
  - VerbalTS-Qwen3 (Diffusion, effective-noise guidance)
  - T2S-Qwen3 2x   (Flow Matching, latent velocity feedback)

Evaluated on Synth-EX test_extreme and test_cf with MainLobe=True, strict seed=0.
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

from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_synthex_unified_both import eval_arr
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen
from train_t2s_synthex import RectifiedFlow, T2SVQVAE, T2SWithQwenProj

OUT = ROOT / "outputs" / "feedback_tca_sweep"
DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
SPLITS = ("test_extreme", "test_cf")


def _mainlobe_proj(x0_tilde: torch.Tensor, x0_bg: torch.Tensor) -> torch.Tensor:
    delta = x0_tilde - x0_bg
    pk = delta.gather(1, delta.abs().argmax(dim=1, keepdim=True))
    sgn = torch.where(pk >= 0, torch.ones_like(pk), -torch.ones_like(pk))
    return x0_bg + sgn * torch.clamp(sgn * delta, min=0.0)


def _compute_gamma(mode: str, param: float, x0_tilde: torch.Tensor, x0_hat: torch.Tensor) -> torch.Tensor:
    B = x0_tilde.shape[0]
    if mode == "fixed":
        return torch.full((B, 1, 1), float(param), device=x0_tilde.device, dtype=x0_tilde.dtype)
    # AST (AAAI 2027) AWFG-style bounded exponential gate: gamma = lambda * (1 - exp(-d))
    d = ((x0_tilde - x0_hat) ** 2).mean(dim=1, keepdim=True)  # (B, 1)
    g = float(param) * (1.0 - torch.exp(-d))
    return g.unsqueeze(-1).clamp(0.0, 1.0)


@torch.no_grad()
def sample_verbalts_sweep(
    host: SynthEXVerbalTSQwen,
    plugin: KernelFixLSIHPlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    device: torch.device,
    t_ca: int,
    fb_mode: str,
    fb_param: float,
    mainlobe: bool = True,
    t_ext: int = 4,
    t_sub: int = 1,
    tau_ext: float = 0.35,
    seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = tau_ext
    plugin.tau_sub = tau_ext
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)
    gens = []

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
            if step <= t_ca:
                if x_bg is None:
                    x_bg = x.clone()
                pn_bg, _ = host.generator.predict_noise(x_bg, tp, attr_emb, t)
                x0_bg = ddim.predict_x0(x_bg, pn_bg, t)[:, 0, :]
                x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=False)

                out = plugin(x0_hat, t, qf, qm)
                ip = out["intent_pred"]
                smasks = ip["seg_frame_masks"]
                rp = ip["regime_probs"]
                is_ext_seg = (rp[:, :, 2] >= tau_ext).float() * ip["active_prob"]
                is_sub_seg = ((rp[:, :, 1] >= tau_ext) & (rp[:, :, 2] < tau_ext)).float() * ip["active_prob"]
                ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                g_b = ip["g_txt_prob"].view(B, 1)
                lock_mask = torch.maximum(
                    (ext_f >= 0.3).float() * float(step <= t_ext),
                    (sub_f >= 0.3).float() * float(step <= t_sub),
                ).unsqueeze(1)
                M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)
                S_bg = stft_1d(x0_bg, win)
                E_cur = out["Y_ev"]
                E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                Y_full = torch.complex(
                    torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                    zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                )
                x0_tilde = istft_1d(Y_full, win)
                if mainlobe:
                    x0_tilde = _mainlobe_proj(x0_tilde, x0_bg)
                E_prev = Y_ev
                if step == 0:
                    x = x0_tilde.unsqueeze(1)
                    continue
                ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                gamma = _compute_gamma(fb_mode, fb_param, x0_tilde, x0_hat)
                blended_noise = (1.0 - gamma) * pred_noise + gamma * eff_noise
                x = ddim.reverse(x, blended_noise, t, noise, is_determin=False)
            else:
                x = ddim.reverse(x, pred_noise, t, noise, is_determin=False)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


@torch.no_grad()
def sample_t2s_sweep(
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
    fb_mode: str,
    fb_param: float,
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
                    x0_tilde = _mainlobe_proj(x0_tilde, x0_hat)
                E_prev = Y_ev
                x_final = x0_tilde

                if (1.0 - t_rf) > 1e-3 and not (fb_mode == "fixed" and fb_param <= 0.0):
                    z1_tilde, _ = ae.encoder(x0_tilde)
                    v_eff = (z1_tilde - z_t) / max(1.0 - t_rf, 1e-3)
                    gamma = _compute_gamma(fb_mode, fb_param, x0_tilde, x0_hat)
                    v_step = (1.0 - gamma) * v + gamma * v_eff

            z_t = rf.euler(z_t, v_step, 1.0 / steps)

        if x_final is None:
            x_final, _ = ae.decoder(z_t, length=128)
            if x_final.ndim == 1:
                x_final = x_final.unsqueeze(0)
        gens.append(x_final.cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def short_line(tag: str, r: dict) -> str:
    return (
        f"  [{tag:20s}] ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} J={r['J-FTSD']:.3f} "
        f"CTTP={r['CTTP']:.2f} ACCR={r['ACCR-All']:.4f} Ext={r['Extreme-Hit']:.3f} "
        f"Sub={r['Sub-Compliance']:.3f} Dbl={r['Double-Peak-Recall']:.3f}"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    results: dict = {"verbalts": {}, "t2s": {}}

    # 1. VerbalTS-Qwen3 (Diffusion)
    print("\n================ 1. VERBALTS-QWEN3 (t_ca x gamma/AWFG, MainLobe) ================", flush=True)
    vckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    vhost = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"])
    vhost.load_state_dict(vckpt["model"])
    vhost.eval()
    vplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    vplug.load_state_dict(torch.load(ROOT / "outputs" / "lsih_kernel_fix" / "lsih_kfix.pt", map_location=device, weights_only=False))

    v_cfgs = [
        (t_ca, mode, val)
        for t_ca in (8, 12, 20)
        for mode, val in (("fixed", 0.3), ("fixed", 0.6), ("fixed", 1.0), ("awfg", 0.6), ("awfg", 0.85), ("awfg", 1.0))
    ]
    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        v0_arr = np.load(ROOT / "outputs" / "verbalts_qwen_host" / f"gen_{sp}.npy").astype(np.float32)
        r_v0 = eval_arr(v0_arr, sp, device)
        print(f"\n-- VerbalTS [{sp}] --", flush=True)
        print(short_line("V0", r_v0), flush=True)
        results["verbalts"][sp] = {"V0": r_v0}
        for t_ca, mode, val in v_cfgs:
            tag = f"t{t_ca}_{mode}_{val}"
            arr = sample_verbalts_sweep(vhost, vplug, q_sp["feats"], q_sp["masks"], device, t_ca, mode, val, mainlobe=True, seed=0)
            r = eval_arr(arr, sp, device)
            results["verbalts"][sp][tag] = r
            print(short_line(tag, r), flush=True)

    # 2. T2S-Qwen3 (2x, Flow Matching)
    print("\n================ 2. T2S-QWEN3 2x (t_ca x gamma/AWFG, MainLobe) ================", flush=True)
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
    tplug.load_state_dict(torch.load(ROOT / "outputs" / "t2s_kfix_2x" / "lsih_kfix_t2s_2x.pt", map_location=device, weights_only=False))

    t_cfgs = [
        (t_ca, mode, val)
        for t_ca in (8, 12, 20)
        for mode, val in (("fixed", 0.0), ("fixed", 0.3), ("fixed", 0.6), ("fixed", 1.0), ("awfg", 0.6), ("awfg", 0.85), ("awfg", 1.0))
    ]
    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        v0_arr = np.load(ROOT / "outputs" / "t2s_qwen_host" / f"gen_{sp}.npy").astype(np.float32)
        pooled = (q_sp["feats"] * q_sp["masks"].unsqueeze(-1)).sum(dim=1) / q_sp["masks"].sum(dim=1, keepdim=True).clamp_min(1.0)
        r_v0 = eval_arr(v0_arr, sp, device)
        print(f"\n-- T2S [{sp}] --", flush=True)
        print(short_line("V0", r_v0), flush=True)
        results["t2s"][sp] = {"V0": r_v0}
        for t_ca, mode, val in t_cfgs:
            tag = f"t{t_ca}_{mode}_{val}"
            arr = sample_t2s_sweep(thost, ae, tplug, pooled, q_sp["feats"], q_sp["masks"], steps, cfg_scale, t_ca, device, mode, val, mainlobe=True, seed=0)
            r = eval_arr(arr, sp, device)
            results["t2s"][sp][tag] = r
            print(short_line(tag, r), flush=True)

    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
