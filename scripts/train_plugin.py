"""Train ExtremeAffinePlugin (Pi_psi) on frozen VerbalTS latents & evaluate closed-loop DDIM sampling."""

from __future__ import annotations

import argparse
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

from plugin import ExtremeAffinePlugin, SpectralScheduler, parse_batch_intents, stft_1d  # noqa: E402
from synthex.eval_models import tokenize_text  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
HOST_CKPT = ROOT / "outputs" / "verbalts_host" / "best.pt"
KERNEL_NPZ = ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "verbalts_plus_plugin_v2"


def compute_bin_std(r_gt: np.ndarray, device: torch.device) -> np.ndarray:
    """Compute per-frequency bin std (15,) on f=2..16 of training residuals."""
    stds = []
    specs = []
    for i in range(0, min(len(r_gt), 4000), 256):
        xb = torch.from_numpy(r_gt[i : i + 256].astype(np.float32)).to(device)
        S = stft_1d(xb)[:, 2:, :]  # (B, 15, 33)
        specs.append(S.real.cpu())
        specs.append(S.imag.cpu())
    cat = torch.cat(specs, dim=0)  # (N*2, 15, 33)
    bin_std = cat.std(dim=(0, 2)).clamp_min(1e-3).numpy()
    return bin_std


@torch.no_grad()
def cache_host_latents(
    host: SynthEXVerbalTS,
    x0_all: np.ndarray,
    ids_all: np.ndarray,
    mask_all: np.ndarray,
    t_ca: int,
    draws_per_sample: int,
    device: torch.device,
):
    """Cache (x0_hat, t, sample_idx) from frozen VerbalTS over t in [0, t_ca]."""
    host.eval()
    ddpm = host.generator.ddpm
    ddim = host.generator.ddim
    N = len(x0_all)
    tp_single = torch.arange(128, dtype=torch.float32, device=device)

    x0_hats = []
    t_list = []
    idx_list = []

    for d in range(draws_per_sample):
        for i in range(0, N, 256):
            xb = torch.from_numpy(x0_all[i : i + 256]).to(device)  # (B, 1, 128)
            ib = torch.from_numpy(ids_all[i : i + 256]).to(device)
            mb = torch.from_numpy(mask_all[i : i + 256]).to(device)
            B = xb.shape[0]
            t = torch.randint(0, t_ca + 1, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(xb)
            xt = ddpm.forward(xb, t, noise)
            tokens, pad = host.attr_en(ib, mb)
            attr_emb = host.cond_projector(tokens, t, pad)
            tp = tp_single.unsqueeze(0).expand(B, -1)
            pred_noise, _ = host.generator.predict_noise(xt, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(xt, pred_noise, t)[:, 0, :].clamp(-8.0, 8.0)

            x0_hats.append(x0_hat.cpu())
            t_list.append(t.cpu())
            idx_list.append(torch.arange(i, i + B, dtype=torch.long))

    return torch.cat(x0_hats, dim=0), torch.cat(t_list, dim=0), torch.cat(idx_list, dim=0)


def build_time_event_mask(meta: dict, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    """Return (B, 128) float mask=1 inside [ts-2, te+2] of ground-truth events."""
    m = np.zeros((len(indices), 128), dtype=np.float32)
    valid = meta["ev_valid"][indices]
    ts = meta["ev_ts"][indices]
    te = meta["ev_te"][indices]
    for b in range(len(indices)):
        for j in range(valid.shape[1]):
            if valid[b, j]:
                s = max(0, int(ts[b, j]) - 2)
                e = min(128, int(te[b, j]) + 3)
                m[b, s:e] = 1.0
    return torch.from_numpy(m).to(device)


@torch.no_grad()
def sample_with_plugin(
    host: SynthEXVerbalTS,
    plugin: ExtremeAffinePlugin,
    caps: list[str],
    vocab: dict[str, int],
    t_ca: int,
    device: torch.device,
    seed: int = 0,
    t_lock: int = 0,
    lock_mode: str = "hard",
) -> np.ndarray:
    """Anti-pushback sampling modes inside text-specified event frames:
    - lock_mode='hard' (with t_lock > 0): hard replace x0_hat with x0_prev for step <= t_lock.
    - lock_mode='smooth_lambda': input-side blend with lambda_t = 1 - alpha_bar_t.
    - lock_mode='smooth_out': output-side smooth trust handover with lambda_t = 1 - alpha_bar_t
      (plugin always sees fresh x0_hat so it never compounds; output blends x0_plugin and x0_prev).
    - lock_mode='none' (or t_lock <= 0 with hard): no lock."""
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    ddim = host.generator.ddim
    ids, mask, _ = tokenize_text(caps, vocab=vocab)
    tp_single = torch.arange(128, dtype=torch.float32, device=device)

    gens = []
    for i in range(0, len(caps), 128):
        ib = torch.from_numpy(ids[i : i + 128]).to(device)
        mb = torch.from_numpy(mask[i : i + 128]).to(device)
        batch_caps = caps[i : i + 128]
        intent = parse_batch_intents(batch_caps, device)
        B = ib.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(ib, mb)

        x = torch.randn((B, 1, 128), device=device)
        x_bg: torch.Tensor | None = None
        # Time-domain event mask from segment frame mask (frame tau covers t ~ 4*tau)
        m_time = intent["frame_mask"].repeat_interleave(4, dim=1)[:, :128]
        m_time = (m_time * intent["g_txt"].view(B, 1)).clamp(0.0, 1.0)
        x0_prev: torch.Tensor | None = None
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
                if x0_prev is not None:
                    if lock_mode == "smooth_lambda":
                        lam_t = (ddim.one_minus_alpha_bar_sqrt[t] ** 2).view(B, 1)
                        x0_blend = lam_t * x0_hat + (1.0 - lam_t) * x0_prev
                        x0_hat = (1.0 - m_time) * x0_bg + m_time * x0_blend
                    elif lock_mode == "hard" and t_lock > 0 and step <= t_lock:
                        x0_hat = (1.0 - m_time) * x0_bg + m_time * x0_prev
                out = plugin(x0_hat, t, ib, mb, intent, g_time=g_time)
                x0_plugin = out["x0_tilde"]
                if lock_mode == "smooth_out" and x0_prev is not None:
                    lam_t = (ddim.one_minus_alpha_bar_sqrt[t] ** 2).view(B, 1)
                    x0_ev = lam_t * x0_plugin + (1.0 - lam_t) * x0_prev
                else:
                    x0_ev = x0_plugin
                # Strict non-event isolation using unperturbed host background x0_bg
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--t_ca", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--t_lock", type=int, default=0)
    parser.add_argument("--out_name", type=str, default="verbalts_plus_plugin_v2")
    parser.add_argument("--data_dir", type=Path, default=DATA)
    parser.add_argument("--host_ckpt", type=Path, default=HOST_CKPT)
    parser.add_argument("--kernel_npz", type=Path, default=KERNEL_NPZ)
    parser.add_argument("--test_splits", nargs="+", default=["test_id", "test_extreme", "test_morph_sub", "test_cf"])
    args = parser.parse_args()

    global OUT
    OUT = ROOT / "outputs" / args.out_name
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load frozen host
    ckpt = torch.load(args.host_ckpt, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    # 2. Load data & offline kernels
    tr_x = np.load(args.data_dir / "train_ts.npy").astype(np.float32)
    tr_x_1c = np.transpose(tr_x, (0, 2, 1))
    tr_caps = [str(c) for c in np.load(args.data_dir / "train_text_caps.npy", allow_pickle=True)]
    tr_meta = dict(np.load(args.data_dir / "train_meta_gt.npz"))
    tr_ids, tr_mask, _ = tokenize_text(tr_caps, vocab=vocab)

    knpz = np.load(args.kernel_npz)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    print(f"Caching frozen VerbalTS latents over t in [0, {args.t_ca}] ({args.draws}x)...", flush=True)
    x0_hats, t_cache, idx_cache = cache_host_latents(
        host, tr_x_1c, tr_ids, tr_mask, args.t_ca, args.draws, device
    )
    print(f"Cached {len(x0_hats)} samples.", flush=True)

    # Filter cache to active extreme/sub-threshold captions for focused plugin training
    # (non-extreme captions are already identity-gated by g_txt=0!)
    intents_all = [parse_batch_intents([c], torch.device("cpu")) for c in tr_caps]
    has_ext_arr = np.array([int(d["g_txt"].item()) for d in intents_all], dtype=bool)
    keep_mask = has_ext_arr[idx_cache.numpy()]
    x0_hats = x0_hats[keep_mask]
    t_cache = t_cache[keep_mask]
    idx_cache = idx_cache[keep_mask]
    print(f"Filtered to {len(x0_hats)} event-bearing cached pairs.", flush=True)

    # 3. Init plugin Pi_psi
    plugin = ExtremeAffinePlugin(
        vocab_size=len(vocab),
        kernels_real=knpz["kernels_real"],
        kernels_imag=knpz["kernels_imag"],
        bin_std=bin_std,
        d_model=64,
        n_steps=50,
        kernel_pol=knpz["polarity"] if "polarity" in knpz else None,
    ).to(device)
    n_params = sum(p.numel() for p in plugin.parameters() if p.requires_grad)
    print(f"ExtremeAffinePlugin trainable params: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(plugin.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=args.batch_size, shuffle=True)
    tr_x_flat = tr_x[:, :, 0]

    for ep in range(1, args.epochs + 1):
        plugin.train()
        losses_log = []
        for xh_b, t_b, idx_b in loader:
            xh_b, t_b = xh_b.to(device), t_b.to(device)
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            ib = torch.from_numpy(tr_ids[idx_np]).to(device)
            mb = torch.from_numpy(tr_mask[idx_np]).to(device)
            batch_caps = [tr_caps[k] for k in idx_np]
            intent = parse_batch_intents(batch_caps, device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)  # (B, 128)

            out = plugin(xh_b, t_b, ib, mb, intent, g_time=1.0)
            x0_tilde = out["x0_tilde"]
            Y = out["Y"]

            # 1) Event-region waveform L1 + 1st-order diff L1 (3x weight on extreme events)
            has_ext_seg = (intent["seg_regime"] == 2).any(dim=1).float().view(xh_b.shape[0], 1)
            ev_w = 1.0 + 2.0 * has_ext_seg
            l_wav = (ev_w * m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            dx_tilde = x0_tilde[:, 1:] - x0_tilde[:, :-1]
            dx_gt = x0_gt[:, 1:] - x0_gt[:, :-1]
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (ev_w * m_diff * (dx_tilde - dx_gt).abs()).sum() / m_diff.sum().clamp_min(1.0)

            # 1b) Extreme peak-prominence hinge/matching loss so extreme events cross theta_ext=1.80
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            pred_res_ev = (x0_tilde - b_gt_t).abs() * m_time
            gt_res_ev = (x0_gt - b_gt_t).abs() * m_time
            ext_sample_mask = (intent["seg_regime"] == 2).any(dim=1).float()
            l_ext_peak = (ext_sample_mask * (pred_res_ev.amax(dim=1) - gt_res_ev.amax(dim=1)).abs()).sum() / ext_sample_mask.sum().clamp_min(1.0)

            # 2) Spectral event-band L1 (complex + mag) inside segment frame mask
            S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
            Y_ev = out["Y_ev"]
            M_spec = intent["frame_mask"].unsqueeze(1)  # (B, 1, 33)
            denom = (M_spec.sum() * 15.0).clamp_min(1.0)
            l_spec = (
                (M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum()
                + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum()
                + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()
            ) / denom

            # 3) STFT round-trip consistency loss
            S_rt = stft_1d(x0_tilde)
            l_consist = F.mse_loss(S_rt.real, Y.real) + F.mse_loss(S_rt.imag, Y.imag)

            # 4) Background preservation on non-event timesteps
            bg_mask = 1.0 - m_time
            l_bg = (bg_mask * (x0_tilde - xh_b) ** 2).sum() / bg_mask.sum().clamp_min(1.0)

            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_peak + 0.5 * l_spec + 0.1 * l_consist + 0.5 * l_bg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            losses_log.append(float(loss.detach()))

        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Plugin Pi_psi] epoch {ep:02d}/{args.epochs} loss={np.mean(losses_log):.4f}", flush=True)

    torch.save({"plugin": plugin.state_dict(), "bin_std": bin_std, "t_ca": args.t_ca}, OUT / "plugin.pt")

    # 4. Closed-loop DDIM sampling on test splits
    for split in args.test_splits:
        caps = [str(c) for c in np.load(args.data_dir / f"{split}_text_caps.npy", allow_pickle=True)]
        gen_arr = sample_with_plugin(host, plugin, caps, vocab, args.t_ca, device, seed=0, t_lock=args.t_lock)
        if args.t_lock > 0:
            # Ablation arm with the same trained plugin but no anti-pushback lock (pure V2 sampling)
            abl_dir = OUT / "no_lock"
            abl_dir.mkdir(parents=True, exist_ok=True)
            np.save(abl_dir / f"gen_{split}.npy", sample_with_plugin(host, plugin, caps, vocab, args.t_ca, device, seed=0, t_lock=0))
        np.save(OUT / f"gen_{split}.npy", gen_arr)
        print(f"Sampled +Plugin {split}: {gen_arr.shape}", flush=True)


if __name__ == "__main__":
    main()
