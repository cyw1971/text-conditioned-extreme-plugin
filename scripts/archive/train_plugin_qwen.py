"""Train & evaluate V3.1 plugin with frozen Qwen3-Embedding-0.6B token features."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_synthex import eval_accr, eval_cttp_and_jftsd
from plugin import ExtremeAffinePlugin, SpectralScheduler, parse_batch_intents, stft_1d
from synthex.eval_models import tokenize_text
from train_plugin import build_time_event_mask, cache_host_latents, compute_bin_std
from train_verbalts_host import SynthEXVerbalTS

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
HOST_CKPT = ROOT / "outputs" / "verbalts_host" / "best.pt"
KERNEL_NPZ = ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "host120_plugin_v3_1_qwen"


@torch.no_grad()
def sample_with_qwen_plugin(
    host: SynthEXVerbalTS,
    plugin: ExtremeAffinePlugin,
    caps: list[str],
    q_feats: torch.Tensor,
    q_masks: torch.Tensor,
    host_vocab: dict[str, int],
    t_ca: int,
    t_lock: int,
    device: torch.device,
    seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    ddim = host.generator.ddim
    ids, mask, _ = tokenize_text(caps, vocab=host_vocab)
    tp_single = torch.arange(128, dtype=torch.float32, device=device)

    gens = []
    for i in range(0, len(caps), 128):
        ib = torch.from_numpy(ids[i : i + 128]).to(device)
        mb = torch.from_numpy(mask[i : i + 128]).to(device)
        qf = q_feats[i : i + 128].to(device)
        qm = q_masks[i : i + 128].to(device)
        intent = parse_batch_intents(caps[i : i + 128], device)
        B = ib.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(ib, mb)

        x = torch.randn((B, 1, 128), device=device)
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

            if step <= t_ca and float(g_time.max()) > 0.0:
                if t_lock > 0 and step <= t_lock and x0_prev is not None:
                    x0_hat = (1.0 - m_time) * x0_hat + m_time * x0_prev
                out = plugin(x0_hat, t, qf, qm, intent, g_time=g_time)
                x0_tilde = m_time * out["x0_tilde"] + (1.0 - m_time) * x0_hat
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
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    tr_x_1c = np.transpose(tr_x, (0, 2, 1))
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    tr_ids, tr_mask, _ = tokenize_text(tr_caps, vocab=vocab)

    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    q_feats_tr, q_masks_tr = q_tr["feats"], q_tr["masks"]

    knpz = np.load(KERNEL_NPZ)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    t_ca, epochs = 16, 30
    t_lock = int(os.environ.get("T_LOCK", "2"))
    eval_only = os.environ.get("EVAL_ONLY", "0") == "1"
    plugin = ExtremeAffinePlugin(
        vocab_size=len(vocab),
        kernels_real=knpz["kernels_real"],
        kernels_imag=knpz["kernels_imag"],
        bin_std=bin_std,
        d_model=64,
        n_steps=50,
        txt_in_dim=q_feats_tr.shape[-1],
    ).to(device)
    print(f"Qwen-Plugin trainable params: {sum(p.numel() for p in plugin.parameters() if p.requires_grad):,}", flush=True)

    if eval_only:
        pckpt = torch.load(OUT / "plugin.pt", map_location=device, weights_only=False)
        plugin.load_state_dict(pckpt["plugin"])
    else:
        x0_hats, t_cache, idx_cache = cache_host_latents(host, tr_x_1c, tr_ids, tr_mask, t_ca, 2, device)
        intents_all = [parse_batch_intents([c], torch.device("cpu")) for c in tr_caps]
        has_ext_arr = np.array([int(d["g_txt"].item()) for d in intents_all], dtype=bool)
        keep = has_ext_arr[idx_cache.numpy()]
        x0_hats, t_cache, idx_cache = x0_hats[keep], t_cache[keep], idx_cache[keep]
        opt = torch.optim.AdamW(plugin.parameters(), lr=2e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
        tr_x_flat = tr_x[:, :, 0]

        for ep in range(1, epochs + 1):
            plugin.train()
            losses_log = []
            for xh_b, t_b, idx_b in loader:
                xh_b, t_b = xh_b.to(device), t_b.to(device)
                idx_np = idx_b.numpy()
                x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
                qf = q_feats_tr[idx_np].to(device)
                qm = q_masks_tr[idx_np].to(device)
                intent = parse_batch_intents([tr_caps[k] for k in idx_np], device)
                m_time = build_time_event_mask(tr_meta, idx_np, device)

                out = plugin(xh_b, t_b, qf, qm, intent, g_time=1.0)
                x0_tilde, Y = out["x0_tilde"], out["Y"]

                has_ext_seg = (intent["seg_regime"] == 2).any(dim=1).float().view(xh_b.shape[0], 1)
                ev_w = 1.0 + 2.0 * has_ext_seg
                l_wav = (ev_w * m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
                dx_t, dx_g = x0_tilde[:, 1:] - x0_tilde[:, :-1], x0_gt[:, 1:] - x0_gt[:, :-1]
                m_diff = m_time[:, 1:] * m_time[:, :-1]
                l_diff = (ev_w * m_diff * (dx_t - dx_g).abs()).sum() / m_diff.sum().clamp_min(1.0)

                b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
                ext_m = (intent["seg_regime"] == 2).any(dim=1).float()
                l_ext_pk = (ext_m * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / ext_m.sum().clamp_min(1.0)

                S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
                Y_ev = out["Y_ev"]
                M_spec = intent["frame_mask"].unsqueeze(1)
                denom = (M_spec.sum() * 15.0).clamp_min(1.0)
                l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom

                S_rt = stft_1d(x0_tilde)
                l_consist = F.mse_loss(S_rt.real, Y.real) + F.mse_loss(S_rt.imag, Y.imag)
                bg_mask = 1.0 - m_time
                l_bg = (bg_mask * (x0_tilde - xh_b) ** 2).sum() / bg_mask.sum().clamp_min(1.0)

                loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.1 * l_consist + 0.5 * l_bg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
                opt.step()
                losses_log.append(float(loss.detach()))
            sched.step()
            if ep % 5 == 0 or ep == 1:
                print(f"[Qwen-V3.1] epoch {ep:02d}/{epochs} loss={np.mean(losses_log):.4f}", flush=True)

        torch.save({"plugin": plugin.state_dict(), "bin_std": bin_std}, OUT / "plugin.pt")

    for sp in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
        caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
        meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gen = sample_with_qwen_plugin(host, plugin, caps, q_sp["feats"], q_sp["masks"], vocab, t_ca, t_lock, device, seed=0)
        np.save(OUT / f"gen_{sp}.npy", gen)
        d = eval_cttp_and_jftsd(gen, caps, device)
        a = eval_accr(gen, meta, device)
        print(
            f"Qwen-V3.1 | {sp:14s} | CTTP={d['CTTP']:.2f} JFTSD={d['J-FTSD']:.3f} "
            f"ACCR={a['ACCR-All']:.3f} Seg={a['ACCR-Seg']:.3f} "
            f"Ext={a['Extreme-Hit']:.3f} Sub={a['Sub-Compliance']:.3f} "
            f"Dbl={a['Double-Peak-Recall']:.3f} FTR={a['False-Trigger-Rate']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
