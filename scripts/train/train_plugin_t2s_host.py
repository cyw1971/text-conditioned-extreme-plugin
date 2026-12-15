"""Train & evaluate V3.1 (k-Shape + Flow Matching smooth_out) plugin on frozen T2S host (Synth-EX)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
sys.path.insert(0, str(T2S_DIR))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# Import train_t2s_synthex first so timm shim is registered before T2SDiT
from train_t2s_synthex import T2SWithQwenProj, load_pooled_qwen  # noqa: E402
from model.backbone.rectified_flow import RectifiedFlow  # noqa: E402
from model.pretrained.vqvae import vqvae as T2SVQVAE  # noqa: E402
from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from plugin import ExtremeAffinePlugin, SpectralScheduler, parse_batch_intents, stft_1d  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
HOST_DIR = ROOT / "outputs" / "t2s_qwen_host"
KERNEL_NPZ = ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "t2s_qwen_plus_v31_kshape"


@torch.no_grad()
def cache_t2s_endpoints(
    host: T2SWithQwenProj,
    ae: T2SVQVAE,
    x0_all: np.ndarray,
    pooled_emb: torch.Tensor,
    t_ca: int,
    draws_per_sample: int,
    device: torch.device,
    steps: int = 50,
    cfg_scale: float = 3.0,
):
    """Cache decoded clean endpoint x0_hat from frozen T2S over remaining noise t_step in [0, t_ca]."""
    rf = RectifiedFlow()
    host.eval()
    ae.eval()
    N = len(x0_all)
    x0_hats, t_list, idx_list = [], [], []
    for _ in range(draws_per_sample):
        for i in range(0, N, 256):
            xb = torch.from_numpy(x0_all[i : i + 256]).to(device)
            eb = pooled_emb[i : i + 256].to(device)
            B = xb.shape[0]
            z1, _ = ae.encoder(xb)
            t_step = torch.randint(0, t_ca + 1, (B,), device=device, dtype=torch.long)
            t_rf = 1.0 - (t_step.float() / float(steps))  # t_rf in [0.6, 1.0]
            z_t, _ = rf.create_flow(z1, t_rf)
            v_uncond = host(z_t, t_rf, None)
            v_cond = host(z_t, t_rf, eb)
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
            z1_hat = z_t + (1.0 - t_rf[:, None, None]) * v
            x0_hat, _ = ae.decoder(z1_hat, length=128)
            if x0_hat.ndim == 1:
                x0_hat = x0_hat.unsqueeze(0)
            x0_hats.append(x0_hat.clamp(-8.0, 8.0).cpu())
            t_list.append(t_step.cpu())
            idx_list.append(torch.arange(i, i + B, dtype=torch.long))
    return torch.cat(x0_hats, dim=0), torch.cat(t_list, dim=0), torch.cat(idx_list, dim=0)


@torch.no_grad()
def sample_t2s_with_plugin(
    host: T2SWithQwenProj,
    ae: T2SVQVAE,
    plugin: ExtremeAffinePlugin,
    caps: list[str],
    pooled_emb: torch.Tensor,
    q_feats: torch.Tensor,
    q_masks: torch.Tensor,
    t_ca: int,
    device: torch.device,
    steps: int = 50,
    cfg_scale: float = 3.0,
    lock_mode: str = "smooth_out",
    t_lock: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Flow Matching sampling with STFT extreme plugin & lambda_t = (1 - t_rf) smooth_out."""
    torch.manual_seed(seed)
    rf = RectifiedFlow()
    host.eval()
    ae.eval()
    plugin.eval()
    gens = []
    for i in range(0, len(caps), 128):
        eb = pooled_emb[i : i + 128].to(device)
        qf = q_feats[i : i + 128].to(device)
        qm = q_masks[i : i + 128].to(device)
        batch_caps = caps[i : i + 128]
        intent = parse_batch_intents(batch_caps, device)
        B = eb.shape[0]

        z_t = torch.randn((B, 64, 30), device=device)
        m_time = (intent["frame_mask"].repeat_interleave(4, dim=1)[:, :128] * intent["g_txt"].view(B, 1)).clamp(0.0, 1.0)
        x0_prev = None
        scheduler = SpectralScheduler(tau_sbd=0.08, tau_see=1.50, t_max_gate=t_ca, t_min_always=4)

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
                g_time, _ = scheduler.step(x0_hat, min(t_step_int, steps - 1), intent["frame_mask"])
                if float(g_time.max()) > 0.0:
                    if lock_mode == "hard" and t_lock > 0 and t_step_int <= t_lock and x0_prev is not None:
                        x0_hat = (1.0 - m_time) * x0_hat + m_time * x0_prev
                    out = plugin(x0_hat, t_idx, qf, qm, intent, g_time=g_time)
                    x0_plugin = out["x0_tilde"]
                    if lock_mode == "smooth_out" and x0_prev is not None:
                        lam_t = float(1.0 - t_rf)  # remaining noise ratio in Rectified Flow
                        x0_ev = lam_t * x0_plugin + (1.0 - lam_t) * x0_prev
                    else:
                        x0_ev = x0_plugin
                    x0_tilde = m_time * x0_ev + (1.0 - m_time) * x0_hat
                    x0_prev = x0_tilde
                else:
                    x0_prev = x0_hat if x0_prev is None else x0_prev

            z_t = rf.euler(z_t, v, 1.0 / steps)

        if x0_prev is not None:
            x_final = x0_prev
        else:
            x_final, _ = ae.decoder(z_t, length=128)
            if x_final.ndim == 1:
                x_final = x_final.unsqueeze(0)
        gens.append(x_final.cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load frozen LA-VAE & T2S DiT
    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(HOST_DIR / "lavae.pt", map_location=device, weights_only=False))
    for p in ae.parameters():
        p.requires_grad_(False)
    ae.eval()

    dckpt = torch.load(HOST_DIR / "best_dit.pt", map_location=device, weights_only=False)
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(dckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()
    steps = int(dckpt.get("steps", 50))
    cfg_scale = float(dckpt.get("cfg_scale", 3.0))

    tr_x = np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    q_feats_tr, q_masks_tr = q_tr["feats"], q_tr["masks"]
    tr_pooled = load_pooled_qwen("train")

    knpz = np.load(KERNEL_NPZ)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    t_ca, epochs = 20, 30
    plugin = ExtremeAffinePlugin(
        vocab_size=10,
        kernels_real=knpz["kernels_real"],
        kernels_imag=knpz["kernels_imag"],
        bin_std=bin_std,
        d_model=64,
        n_steps=steps,
        txt_in_dim=int(q_feats_tr.shape[-1]),
        kernel_pol=knpz["polarity"] if "polarity" in knpz else None,
    ).to(device)
    print(f"V3.1 on T2S trainable params: {sum(p.numel() for p in plugin.parameters() if p.requires_grad):,}", flush=True)

    print(f"Caching frozen T2S endpoints over t_step in [0, {t_ca}] (2x)...", flush=True)
    x0_hats, t_cache, idx_cache = cache_t2s_endpoints(host, ae, tr_x, tr_pooled, t_ca, 2, device, steps=steps, cfg_scale=cfg_scale)
    intents_all = [parse_batch_intents([c], torch.device("cpu")) for c in tr_caps]
    has_ext_arr = np.array([int(d["g_txt"].item()) for d in intents_all], dtype=bool)
    keep = has_ext_arr[idx_cache.numpy()]
    x0_hats, t_cache, idx_cache = x0_hats[keep], t_cache[keep], idx_cache[keep]
    print(f"Filtered to {len(x0_hats)} event-bearing cached pairs.", flush=True)

    opt = torch.optim.AdamW(plugin.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)

    for ep in range(1, epochs + 1):
        plugin.train()
        losses = []
        for xh_b, t_b, idx_b in loader:
            xh_b, t_b = xh_b.to(device), t_b.to(device)
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x[idx_np]).to(device)
            qf_b = q_feats_tr[idx_np].to(device)
            qm_b = q_masks_tr[idx_np].to(device)
            intent = parse_batch_intents([tr_caps[k] for k in idx_np], device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)

            out = plugin(xh_b, t_b, qf_b, qm_b, intent, g_time=1.0)
            x0_tilde, Y = out["x0_tilde"], out["Y"]

            has_ext_seg = (intent["seg_regime"] == 2).any(dim=1).float().view(xh_b.shape[0], 1)
            ev_w = 1.0 + 2.0 * has_ext_seg
            l_wav = (ev_w * m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (ev_w * m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)

            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            ext_m = (intent["seg_regime"] == 2).any(dim=1).float()
            l_ext_peak = (ext_m * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / ext_m.sum().clamp_min(1.0)

            S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
            Y_ev = out["Y_ev"]
            M_spec = intent["frame_mask"].unsqueeze(1)
            denom = (M_spec.sum() * 15.0).clamp_min(1.0)
            l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom

            S_rt = stft_1d(x0_tilde)
            l_consist = F.mse_loss(S_rt.real, Y.real) + F.mse_loss(S_rt.imag, Y.imag)
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)

            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_peak + 0.5 * l_spec + 0.1 * l_consist + 0.5 * l_bg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Plugin-T2S] epoch {ep:02d}/{epochs} loss={np.mean(losses):.4f}", flush=True)

    torch.save({"plugin": plugin.state_dict(), "bin_std": bin_std, "t_ca": t_ca}, OUT / "plugin.pt")

    # Evaluate smooth_out and hard (t_lock=4) on all 4 splits
    all_res = {}
    for mode in ("smooth_out", "hard"):
        mdir = OUT / mode
        mdir.mkdir(parents=True, exist_ok=True)
        all_res[mode] = {}
        for split in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
            caps = [str(c) for c in np.load(DATA / f"{split}_text_caps.npy", allow_pickle=True)]
            meta = dict(np.load(DATA / f"{split}_meta_gt.npz"))
            q_sp = torch.load(QWEN_CACHE / f"{split}.pt", map_location="cpu", weights_only=False)
            sp_pooled = load_pooled_qwen(split)
            gen = sample_t2s_with_plugin(
                host, ae, plugin, caps, sp_pooled, q_sp["feats"], q_sp["masks"], t_ca, device,
                steps=steps, cfg_scale=cfg_scale, lock_mode=mode, t_lock=4, seed=0,
            )
            np.save(mdir / f"gen_{split}.npy", gen)
            dist = eval_cttp_and_jftsd(gen, caps, device)
            accr = eval_accr(gen, meta, device)
            all_res[mode][split] = {**dist, **accr}
            print(f"[T2S+{mode}][{split}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f}", flush=True)

    (OUT / "eval_summary.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
