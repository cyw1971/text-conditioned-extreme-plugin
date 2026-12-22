"""Zero-retrain test of space-aligned AWFG on T2S-Qwen3 2x (Synth-EX test_extreme & test_cf):
  1) Latent-space gating: d_z = mean((z1_tilde - z1_hat)^2)
  2) Event-masked waveform gating: d_ev = masked_mean((x0_tilde - x0_hat)^2, m_time)
  3) Earlier ODE onset: t_on in {20, 30, 35}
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
from sweep_feedback_and_tca import _mainlobe_proj, short_line
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import RectifiedFlow, T2SVQVAE, T2SWithQwenProj

OUT = ROOT / "outputs" / "t2s_latent_awfg"
DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
SPLITS = ("test_extreme", "test_cf")


@torch.no_grad()
def sample_t2s_aligned_awfg(
    host: T2SWithQwenProj,
    ae: T2SVQVAE,
    plugin: KernelFixLSIHPlugin,
    pooled_emb: torch.Tensor,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    steps: int,
    cfg_scale: float,
    t_on: int,
    device: torch.device,
    gate_space: str,
    lam: float,
    k_scale: float,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    rf = RectifiedFlow()
    host.eval(); ae.eval(); plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = 0.35
    plugin.tau_sub = 0.35
    win = make_hann(device)
    gens, gammas = [], []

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
            v = host(z_t, t_vec, None) + cfg_scale * (host(z_t, t_vec, eb) - host(z_t, t_vec, None))
            v_step = v

            if t_step_int <= t_on:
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
                x0_tilde = _mainlobe_proj(istft_1d(Y_full, win), x0_hat)
                E_prev = Y_ev
                x_final = x0_tilde

                if (1.0 - t_rf) > 1e-3:
                    z1_tilde, _ = ae.encoder(x0_tilde)
                    v_eff = (z1_tilde - z_t) / max(1.0 - t_rf, 1e-3)
                    if gate_space == "fixed":
                        gamma = torch.full((B, 1, 1), lam, device=device, dtype=z_t.dtype)
                    elif gate_space == "latent_z":
                        d = ((z1_tilde - z1_hat) ** 2).mean(dim=(1, 2))  # (B,)
                        gamma = (lam * (1.0 - torch.exp(-k_scale * d))).view(B, 1, 1).clamp(0.0, 1.0)
                    elif gate_space == "event_x":
                        # Upsample frame mask (B, 15) -> (B, 128)
                        m_time = F.interpolate(M_spec, size=128, mode="linear", align_corners=False).squeeze(1)
                        denom = m_time.sum(dim=1).clamp_min(1.0)
                        d = (((x0_tilde - x0_hat) ** 2) * m_time).sum(dim=1) / denom
                        gamma = (lam * (1.0 - torch.exp(-k_scale * d))).view(B, 1, 1).clamp(0.0, 1.0)
                    else:
                        raise ValueError(gate_space)
                    gammas.append(float(gamma.mean().item()))
                    v_step = (1.0 - gamma) * v + gamma * v_eff

            z_t = rf.euler(z_t, v_step, 1.0 / steps)

        if x_final is None:
            x_final, _ = ae.decoder(z_t, length=128)
            if x_final.ndim == 1:
                x_final = x_final.unsqueeze(0)
        gens.append(x_final.cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32), float(np.mean(gammas)) if gammas else 0.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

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

    cfgs = [
        ("t20_fixed_1.0", 20, "fixed", 1.0, 1.0),
        ("t20_z_l1.0_k5", 20, "latent_z", 1.0, 5.0),
        ("t20_z_l1.0_k10", 20, "latent_z", 1.0, 10.0),
        ("t30_z_l1.0_k5", 30, "latent_z", 1.0, 5.0),
        ("t35_z_l1.0_k5", 35, "latent_z", 1.0, 5.0),
        ("t30_ev_l1.0_k5", 30, "event_x", 1.0, 5.0),
        ("t30_ev_l1.0_k10", 30, "event_x", 1.0, 10.0),
    ]
    results = {}
    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        v0_arr = np.load(ROOT / "outputs" / "t2s_qwen_host" / f"gen_{sp}.npy").astype(np.float32)
        pooled = (q_sp["feats"] * q_sp["masks"].unsqueeze(-1)).sum(dim=1) / q_sp["masks"].sum(dim=1, keepdim=True).clamp_min(1.0)
        r_v0 = eval_arr(v0_arr, sp, device)
        print(f"\n-- T2S Space-Aligned AWFG [{sp}] --", flush=True)
        print(short_line("Host", r_v0), flush=True)
        results[sp] = {"Host": r_v0}
        for tag, t_on, gsp, lam, k in cfgs:
            arr, mean_g = sample_t2s_aligned_awfg(thost, ae, tplug, pooled, q_sp["feats"], q_sp["masks"], steps, cfg_scale, t_on, device, gsp, lam, k, seed=0)
            r = eval_arr(arr, sp, device)
            r["mean_gamma"] = mean_g
            results[sp][tag] = r
            print(short_line(tag, r) + f" g={mean_g:.3f}", flush=True)

    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
