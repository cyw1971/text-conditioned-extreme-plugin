"""Train & evaluate V3.1 (k-Shape + smooth_out) plugin on frozen VerbalTS-Qwen3 host (Synth-EX)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from plugin import ExtremeAffinePlugin, SpectralScheduler, parse_batch_intents, stft_1d  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
HOST_CKPT = ROOT / "outputs" / "verbalts_qwen_host" / "best.pt"
KERNEL_NPZ = ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "verbalts_qwen_plus_v31_kshape"


@torch.no_grad()
def cache_qwen_host_latents(
    host: SynthEXVerbalTSQwen,
    x0_all: np.ndarray,
    q_feats: torch.Tensor,
    q_masks: torch.Tensor,
    t_ca: int,
    draws_per_sample: int,
    device: torch.device,
):
    host.eval()
    ddpm = host.generator.ddpm
    ddim = host.generator.ddim
    N = len(x0_all)
    tp_single = torch.arange(128, dtype=torch.float32, device=device)

    x0_hats, t_list, idx_list = [], [], []
    for _ in range(draws_per_sample):
        for i in range(0, N, 256):
            xb = torch.from_numpy(x0_all[i : i + 256]).to(device)
            fb = q_feats[i : i + 256].to(device)
            mb = q_masks[i : i + 256].to(device)
            B = xb.shape[0]
            t = torch.randint(0, t_ca + 1, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(xb)
            xt = ddpm.forward(xb, t, noise)
            tokens, pad = host.attr_en(fb, mb)
            attr_emb = host.cond_projector(tokens, t, pad)
            tp = tp_single.unsqueeze(0).expand(B, -1)
            pred_noise, _ = host.generator.predict_noise(xt, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(xt, pred_noise, t)[:, 0, :].clamp(-8.0, 8.0)
            x0_hats.append(x0_hat.cpu())
            t_list.append(t.cpu())
            idx_list.append(torch.arange(i, i + B, dtype=torch.long))
    return torch.cat(x0_hats, dim=0), torch.cat(t_list, dim=0), torch.cat(idx_list, dim=0)


@torch.no_grad()
def sample_with_qwen_host_plugin(
    host: SynthEXVerbalTSQwen,
    plugin: ExtremeAffinePlugin,
    caps: list[str],
    q_feats: torch.Tensor,
    q_masks: torch.Tensor,
    t_ca: int,
    device: torch.device,
    lock_mode: str = "smooth_out",
    t_lock: int = 4,
    seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)

    gens = []
    for i in range(0, len(caps), 128):
        qf = q_feats[i : i + 128].to(device)
        qm = q_masks[i : i + 128].to(device)
        batch_caps = caps[i : i + 128]
        intent = parse_batch_intents(batch_caps, device)
        B = qf.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(qf, qm)

        x = torch.randn((B, 1, 128), device=device)
        x_bg = None
        m_time = (intent["frame_mask"].repeat_interleave(4, dim=1)[:, :128] * intent["g_txt"].view(B, 1)).clamp(0.0, 1.0)
        x0_prev = None
        scheduler = SpectralScheduler(tau_sbd=0.08, tau_see=1.50, t_max_gate=t_ca, t_min_always=4)

        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(x, pred_noise, t)[:, 0, :]
            g_time, _ = scheduler.step(x0_hat, step, intent["frame_mask"])

            if step <= t_ca:
                if x_bg is None:
                    x_bg = x.clone()
                pred_noise_bg, _ = host.generator.predict_noise(x_bg, tp, attr_emb, t)
                x0_bg = ddim.predict_x0(x_bg, pred_noise_bg, t)[:, 0, :]
                x_bg = ddim.reverse(x_bg, pred_noise_bg, t, noise, is_determin=True)
            else:
                x0_bg = x0_hat

            if step <= t_ca and float(g_time.max()) > 0.0:
                if lock_mode == "hard" and t_lock > 0 and step <= t_lock and x0_prev is not None:
                    x0_hat = (1.0 - m_time) * x0_bg + m_time * x0_prev
                out = plugin(x0_hat, t, qf, qm, intent, g_time=g_time)
                x0_plugin = out["x0_tilde"]
                if lock_mode == "smooth_out" and x0_prev is not None:
                    lam_t = (ddim.one_minus_alpha_bar_sqrt[t] ** 2).view(B, 1)
                    x0_ev = lam_t * x0_plugin + (1.0 - lam_t) * x0_prev
                else:
                    x0_ev = x0_plugin
                x0_tilde = m_time * x0_ev + (1.0 - m_time) * x0_bg
                x0_prev = x0_tilde

                if step == 0:
                    x = x0_tilde.unsqueeze(1)
                    continue
                ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                x = ddim.reverse(x, eff_noise, t, noise, is_determin=True)
            else:
                x = ddim.reverse(x, pred_noise, t, noise, is_determin=True)

        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(HOST_CKPT, map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    tr_x_1c = np.transpose(tr_x, (0, 2, 1))
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    q_feats_tr, q_masks_tr = q_tr["feats"], q_tr["masks"]

    knpz = np.load(KERNEL_NPZ)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    t_ca, epochs = 20, 30
    plugin = ExtremeAffinePlugin(
        vocab_size=10,
        kernels_real=knpz["kernels_real"],
        kernels_imag=knpz["kernels_imag"],
        bin_std=bin_std,
        d_model=64,
        n_steps=50,
        txt_in_dim=int(q_feats_tr.shape[-1]),
        kernel_pol=knpz["polarity"] if "polarity" in knpz else None,
    ).to(device)
    print(f"V3.1 (k-Shape, Qwen3-adapter) trainable params: {sum(p.numel() for p in plugin.parameters() if p.requires_grad):,}", flush=True)

    print(f"Caching frozen VerbalTS-Qwen3 latents over t in [0, {t_ca}] (2x)...", flush=True)
    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, tr_x_1c, q_feats_tr, q_masks_tr, t_ca, 2, device)
    intents_all = [parse_batch_intents([c], torch.device("cpu")) for c in tr_caps]
    has_ext_arr = np.array([int(d["g_txt"].item()) for d in intents_all], dtype=bool)
    keep = has_ext_arr[idx_cache.numpy()]
    x0_hats, t_cache, idx_cache = x0_hats[keep], t_cache[keep], idx_cache[keep]
    print(f"Filtered to {len(x0_hats)} event-bearing cached pairs.", flush=True)

    opt = torch.optim.AdamW(plugin.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    tr_x_flat = tr_x[:, :, 0]

    for ep in range(1, epochs + 1):
        plugin.train()
        losses = []
        for xh_b, t_b, idx_b in loader:
            xh_b, t_b = xh_b.to(device), t_b.to(device)
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            qf_b = q_feats_tr[idx_np].to(device)
            qm_b = q_masks_tr[idx_np].to(device)
            intent = parse_batch_intents([tr_caps[k] for k in idx_np], device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)

            out = plugin(xh_b, t_b, qf_b, qm_b, intent, g_time=1.0)
            x0_tilde = out["x0_tilde"]
            Y = out["Y"]

            has_ext_seg = (intent["seg_regime"] == 2).any(dim=1).float().view(xh_b.shape[0], 1)
            ev_w = 1.0 + 2.0 * has_ext_seg
            l_wav = (ev_w * m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            dx_t = x0_tilde[:, 1:] - x0_tilde[:, :-1]
            dx_g = x0_gt[:, 1:] - x0_gt[:, :-1]
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (ev_w * m_diff * (dx_t - dx_g).abs()).sum() / m_diff.sum().clamp_min(1.0)

            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            pred_res_ev = (x0_tilde - b_gt_t).abs() * m_time
            gt_res_ev = (x0_gt - b_gt_t).abs() * m_time
            ext_m = (intent["seg_regime"] == 2).any(dim=1).float()
            l_ext_peak = (ext_m * (pred_res_ev.amax(dim=1) - gt_res_ev.amax(dim=1)).abs()).sum() / ext_m.sum().clamp_min(1.0)

            S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
            Y_ev = out["Y_ev"]
            M_spec = intent["frame_mask"].unsqueeze(1)
            denom = (M_spec.sum() * 15.0).clamp_min(1.0)
            l_spec = (
                (M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum()
                + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum()
                + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()
            ) / denom

            S_rt = stft_1d(x0_tilde)
            l_consist = F.mse_loss(S_rt.real, Y.real) + F.mse_loss(S_rt.imag, Y.imag)
            bg_mask = 1.0 - m_time
            l_bg = (bg_mask * (x0_tilde - xh_b) ** 2).sum() / bg_mask.sum().clamp_min(1.0)

            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_peak + 0.5 * l_spec + 0.1 * l_consist + 0.5 * l_bg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Plugin-QwenHost] epoch {ep:02d}/{epochs} loss={np.mean(losses):.4f}", flush=True)

    torch.save({"plugin": plugin.state_dict(), "bin_std": bin_std, "t_ca": t_ca}, OUT / "plugin.pt")

    # Sample & evaluate smooth_out and hard (t_lock=4) across all 4 test splits
    all_res = {}
    for mode in ("smooth_out", "hard"):
        mdir = OUT / mode
        mdir.mkdir(parents=True, exist_ok=True)
        all_res[mode] = {}
        for split in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
            caps = [str(c) for c in np.load(DATA / f"{split}_text_caps.npy", allow_pickle=True)]
            meta = dict(np.load(DATA / f"{split}_meta_gt.npz"))
            q_sp = torch.load(QWEN_CACHE / f"{split}.pt", map_location="cpu", weights_only=False)
            gen = sample_with_qwen_host_plugin(
                host, plugin, caps, q_sp["feats"], q_sp["masks"], t_ca, device, lock_mode=mode, t_lock=4, seed=0
            )
            np.save(mdir / f"gen_{split}.npy", gen)
            dist = eval_cttp_and_jftsd(gen, caps, device)
            accr = eval_accr(gen, meta, device)
            all_res[mode][split] = {**dist, **accr}
            print(f"[{mode}][{split}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} FTR={accr['False-Trigger-Rate']:.4f}", flush=True)

    (OUT / "eval_summary.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
