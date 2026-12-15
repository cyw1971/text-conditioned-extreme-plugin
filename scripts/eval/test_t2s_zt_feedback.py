"""Test feeding intervened x0_tilde back into T2S Rectified Flow latent z_t (zero retraining).

Compares on rebuilt Synth-EX (all 4 splits, seed=0):
  - V0 (T2S-Qwen3)
  - no_fb (alpha_fb=0.0, baseline output-only diff_lock_4_1)
  - fb_0.5 (alpha_fb=0.5, blended velocity feedback)
  - fb_1.0 (alpha_fb=1.0, full velocity feedback v_eff = (E(x0_tilde) - z_t) / (1 - t_rf))
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "archive") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "archive"))
if str(ROOT / "scripts" / "train") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "train"))
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
sys.path.insert(0, str(T2S_DIR))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_t2s_synthex import T2SWithQwenProj, load_pooled_qwen  # noqa: E402
from model.backbone.rectified_flow import RectifiedFlow  # noqa: E402
from model.pretrained.vqvae import vqvae as T2SVQVAE  # noqa: E402

from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from train_lsih_kernel_fix import KernelFixLSIHPlugin  # noqa: E402
from train_plugin import compute_bin_std  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT = ROOT / "outputs" / "t2s_zt_feedback"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")


@torch.no_grad()
def sample_t2s_diff_lock_fb(
    host: T2SWithQwenProj,
    ae: T2SVQVAE,
    plugin: KernelFixLSIHPlugin,
    pooled_emb: torch.Tensor,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    t_ca: int,
    device: torch.device,
    mode: str = "diff_lock_4_1",
    alpha_fb: float = 0.0,
    steps: int = 50,
    cfg_scale: float = 3.0,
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
            t_rf = j / float(steps)  # 0 -> 1
            t_step_int = int(round((1.0 - t_rf) * steps))  # 50 -> 1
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

                if mode == "diff_lock_4_1":
                    lock_mask = torch.maximum(
                        (ext_f >= 0.3).float() * float(t_step_int <= 4),
                        (sub_f >= 0.3).float() * float(t_step_int <= 1),
                    ).unsqueeze(1)
                    M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)
                else:
                    lock_mask = ((ext_f >= 0.3).float() * float(t_step_int <= 4)).unsqueeze(1)
                    M_spec = (torch.maximum(ext_f, 0.7 * sub_f) * g_b).clamp(0.0, 1.0).unsqueeze(1)

                E_cur = out["Y_ev"]
                E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                Y_full = torch.complex(
                    torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                    zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                )
                x0_tilde = istft_1d(Y_full, win)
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


def eval_arr(arr: np.ndarray, sp: str, device: torch.device) -> dict:
    gt = np.load(DATA / f"{sp}_ts.npy")[:, :, 0].astype(np.float32)
    caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
    meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
    dist = eval_cttp_and_jftsd(arr, caps, device)
    accr = eval_accr(arr, meta, device)
    acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(gt))))
    return {**dist, **accr, "ACF-MAE": acf_m}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(ROOT / "outputs/t2s_qwen_host/lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    dckpt = torch.load(ROOT / "outputs/t2s_qwen_host/best_dit.pt", map_location=device, weights_only=False)
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(dckpt["model"])
    host.eval()
    steps = int(dckpt.get("steps", 50))
    cfg_scale = float(dckpt.get("cfg_scale", 3.0))

    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    knpz = np.load(ROOT / "outputs/spectral_kernels/unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=steps, mode="segment", n_segments=3,
    ).to(device)
    plug.load_state_dict(torch.load(ROOT / "outputs/synthex_unified_both/t2s/lsih_kfix_t2s.pt", map_location=device, weights_only=False))

    res = {}
    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        sp_pooled = load_pooled_qwen(sp)
        t0 = np.load(ROOT / f"outputs/t2s_qwen_host/gen_{sp}.npy").astype(np.float32)
        r0 = eval_arr(t0, sp, device)
        print(f"\n=== T2S [{sp}] ===", flush=True)
        print(f"  [V0    ] CTTP={r0['CTTP']:.2f} J-FTSD={r0['J-FTSD']:.3f} FID={r0['FID']:.3f} ACCR={r0['ACCR-All']:.4f} Ext={r0['Extreme-Hit']:.4f} Sub={r0['Sub-Compliance']:.4f} Dbl={r0['Double-Peak-Recall']:.4f} ACF={r0['ACF-MAE']:.4f}", flush=True)
        res[sp] = {"V0": r0}
        for lbl, alpha in [("no_fb", 0.0), ("fb_0.5", 0.5), ("fb_1.0", 1.0)]:
            arr = sample_t2s_diff_lock_fb(host, ae, plug, sp_pooled, q_sp["feats"], q_sp["masks"], 20, device, mode="diff_lock_4_1", alpha_fb=alpha, steps=steps, cfg_scale=cfg_scale, seed=0)
            np.save(OUT / f"gen_{sp}_{lbl}.npy", arr)
            r = eval_arr(arr, sp, device)
            res[sp][lbl] = r
            print(f"  [{lbl:6s}] CTTP={r['CTTP']:.2f} ({r['CTTP']-r0['CTTP']:+.2f}) J-FTSD={r['J-FTSD']:.3f} ({r['J-FTSD']-r0['J-FTSD']:+.3f}) FID={r['FID']:.3f} ({r['FID']-r0['FID']:+.3f}) ACCR={r['ACCR-All']:.4f} ({(r['ACCR-All']-r0['ACCR-All'])*100:+.2f}pp) Ext={r['Extreme-Hit']:.4f} ({(r['Extreme-Hit']-r0['Extreme-Hit'])*100:+.2f}pp) Sub={r['Sub-Compliance']:.4f} ({(r['Sub-Compliance']-r0['Sub-Compliance'])*100:+.2f}pp) Dbl={r['Double-Peak-Recall']:.4f} ({(r['Double-Peak-Recall']-r0['Double-Peak-Recall'])*100:+.2f}pp) ACF={r['ACF-MAE']:.4f}", flush=True)

    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
