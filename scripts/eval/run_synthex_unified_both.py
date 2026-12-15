"""Unified single-stage KernelFix (LSIH-Seg3 + thresh_0.35 + post-mix renorm + l_topo)
with band-decoupled diff_lock_4_1 / diff_lock_4_0s across BOTH frozen hosts on rebuilt Synth-EX:
  1) VerbalTS-Qwen3 (Diffusion, is_determin=False)
  2) T2S-Qwen3      (Flow Matching / Rectified Flow DiT)

Evaluates all 4 test splits (test_id, test_extreme, test_morph_sub, test_cf) at seed=0
and saves outputs/synthex_unified_both/results.json + gen_test_extreme.npy for Fig 1.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "archive") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "archive"))
if str(ROOT / "scripts" / "train") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "train"))
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(T2S_DIR))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# Register timm shim before importing T2S modules
from train_t2s_synthex import T2SWithQwenProj, load_pooled_qwen  # noqa: E402
from model.backbone.rectified_flow import RectifiedFlow  # noqa: E402
from model.pretrained.vqvae import vqvae as T2SVQVAE  # noqa: E402

from eval_intensity_blending import sample_diff_lock  # noqa: E402
from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME, istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from train_lsih_kernel_fix import KernelFixLSIHPlugin, compute_kernel_topo_loss  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_plugin_t2s_host import cache_t2s_endpoints  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT = ROOT / "outputs" / "synthex_unified_both"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")


@torch.no_grad()
def sample_t2s_diff_lock(
    host: T2SWithQwenProj,
    ae: T2SVQVAE,
    plugin: KernelFixLSIHPlugin,
    pooled_emb: torch.Tensor,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    t_ca: int,
    device: torch.device,
    mode: str = "diff_lock_4_1",
    steps: int = 50,
    cfg_scale: float = 3.0,
    seed: int = 0,
) -> np.ndarray:
    """Band-decoupled diff_lock sampling for Flow Matching (f<=1 always fresh S_bg!)."""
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

            if t_step_int <= t_ca:
                z1_hat = z_t + (1.0 - t_rf) * v
                x0_hat, _ = ae.decoder(z1_hat, length=128)
                if x0_hat.ndim == 1:
                    x0_hat = x0_hat.unsqueeze(0)
                x0_bg = x0_hat
                S_bg = stft_1d(x0_bg, win)

                out = plugin(x0_hat, t_idx, qf, qm)
                ip = out["intent_pred"]
                smasks = ip["seg_frame_masks"]  # (3, 33)
                rp = ip["regime_probs"]         # (B, 3, 3)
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
                elif mode == "diff_lock_4_0s":
                    lock_mask = ((ext_f >= 0.3).float() * float(t_step_int <= 4)).unsqueeze(1)
                    soft_m = torch.maximum(ext_f, 0.7 * sub_f)
                    M_spec = (soft_m * g_b).clamp(0.0, 1.0).unsqueeze(1)
                else:
                    raise ValueError(mode)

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

            z_t = rf.euler(z_t, v, 1.0 / steps)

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


def fmt(label: str, r: dict, ref: dict | None = None) -> str:
    if ref is None:
        return (
            f"  [{label:26s}] CTTP={r['CTTP']:.2f} J-FTSD={r['J-FTSD']:.3f} FID={r['FID']:.3f} "
            f"ACCR={r['ACCR-All']:.4f} Ext={r['Extreme-Hit']:.4f} Sub={r['Sub-Compliance']:.4f} "
            f"Dbl={r['Double-Peak-Recall']:.4f} FTR={r['False-Trigger-Rate']:.4f} ACF={r['ACF-MAE']:.4f}"
        )
    return (
        f"  [{label:26s}] CTTP={r['CTTP']:.2f} ({r['CTTP']-ref['CTTP']:+.2f}) "
        f"J-FTSD={r['J-FTSD']:.3f} ({r['J-FTSD']-ref['J-FTSD']:+.3f}) "
        f"FID={r['FID']:.3f} ({r['FID']-ref['FID']:+.3f}) "
        f"ACCR={r['ACCR-All']:.4f} ({(r['ACCR-All']-ref['ACCR-All'])*100:+.2f}pp) "
        f"Ext={r['Extreme-Hit']:.4f} ({(r['Extreme-Hit']-ref['Extreme-Hit'])*100:+.2f}pp) "
        f"Sub={r['Sub-Compliance']:.4f} ({(r['Sub-Compliance']-ref['Sub-Compliance'])*100:+.2f}pp) "
        f"Dbl={r['Double-Peak-Recall']:.4f} ({(r['Double-Peak-Recall']-ref['Double-Peak-Recall'])*100:+.2f}pp) "
        f"FTR={r['False-Trigger-Rate']:.4f} ACF={r['ACF-MAE']:.4f}"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_x = np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32)
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    results: dict = {"verbalts": {}, "t2s": {}}

    # ==================== 1. VerbalTS-Qwen3 (load trained KernelFix) ====================
    print("\n================ 1. VERBALTS-QWEN3 (all 4 splits, seed=0) ================", flush=True)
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
        print(f"\n-- VerbalTS [{sp}] --", flush=True)
        v0_arr = np.load(ROOT / "outputs" / "verbalts_qwen_host" / f"gen_{sp}.npy").astype(np.float32)
        r_v0 = eval_arr(v0_arr, sp, device)
        print(fmt("V0", r_v0), flush=True)
        results["verbalts"][sp] = {"V0": r_v0}
        for mode in ("diff_lock_4_1", "diff_lock_4_0s"):
            arr = sample_diff_lock(vhost, vplug, q_sp["feats"], q_sp["masks"], 20, device, mode=mode, host_is_qwen=True, seed=0, is_determin=False)
            np.save(vdir / f"gen_{sp}_{mode}.npy", arr)
            r = eval_arr(arr, sp, device)
            print(fmt(mode, r, r_v0), flush=True)
            results["verbalts"][sp][mode] = r

    # ==================== 2. T2S-Qwen3 (train KernelFix + eval all 4 splits) ====================
    print("\n================ 2. T2S-QWEN3 (train KernelFix + eval all 4 splits) ================", flush=True)
    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(ROOT / "outputs" / "t2s_qwen_host" / "lavae.pt", map_location=device, weights_only=False))
    for p in ae.parameters():
        p.requires_grad_(False)
    ae.eval()
    dckpt = torch.load(ROOT / "outputs" / "t2s_qwen_host" / "best_dit.pt", map_location=device, weights_only=False)
    thost = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    thost.load_state_dict(dckpt["model"])
    for p in thost.parameters():
        p.requires_grad_(False)
    thost.eval()
    steps = int(dckpt.get("steps", 50))
    cfg_scale = float(dckpt.get("cfg_scale", 3.0))

    tdir = OUT / "t2s"
    tdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=steps, mode="segment", n_segments=3,
    ).to(device)

    tr_pooled = load_pooled_qwen("train")
    print("Caching frozen T2S endpoints (t_ca=20, 1x)...", flush=True)
    x0_hats, t_cache, idx_cache = cache_t2s_endpoints(thost, ae, tr_x, tr_pooled, 20, 1, device, steps=steps, cfg_scale=cfg_scale)
    opt = torch.optim.AdamW(tplug.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)

    for ep in range(1, 21):
        tplug.train()
        tot_l, tp_l = [], []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = tplug(xh_b.to(device), t_b.to(device), q_tr["feats"][idx_np].to(device), q_tr["masks"][idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            l_topo = compute_kernel_topo_loss(out["k_logits"], tplug.kernel_topo, tr_meta, idx_np, device)
            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
            Y_ev = out["Y_ev"]
            M_spec = out["intent_pred"]["frame_mask"].detach().unsqueeze(1)
            denom = (M_spec.sum() * 15.0).clamp_min(1.0)
            l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int + 0.5 * l_topo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tplug.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
            tp_l.append(float(l_topo.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[T2S-KernelFix] ep {ep:02d}/20 loss={np.mean(tot_l):.4f} l_topo={np.mean(tp_l):.4f}", flush=True)
    torch.save(tplug.state_dict(), tdir / "lsih_kfix_t2s.pt")

    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        sp_pooled = load_pooled_qwen(sp)
        print(f"\n-- T2S [{sp}] --", flush=True)
        t0_arr = np.load(ROOT / "outputs" / "t2s_qwen_host" / f"gen_{sp}.npy").astype(np.float32)
        r_t0 = eval_arr(t0_arr, sp, device)
        print(fmt("V0", r_t0), flush=True)
        results["t2s"][sp] = {"V0": r_t0}
        for mode in ("diff_lock_4_1", "diff_lock_4_0s"):
            arr = sample_t2s_diff_lock(thost, ae, tplug, sp_pooled, q_sp["feats"], q_sp["masks"], 20, device, mode=mode, steps=steps, cfg_scale=cfg_scale, seed=0)
            np.save(tdir / f"gen_{sp}_{mode}.npy", arr)
            r = eval_arr(arr, sp, device)
            print(fmt(mode, r, r_t0), flush=True)
            results["t2s"][sp][mode] = r

    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
