"""Controlled ablation: Intra-Segment Position Refinement (PosRefine) on T2S + V3.1 (t_lock=2).

Adds:
  1) Host-context energy & low-freq curvature position prior head (use_pos_refine=True)
  2) Explicit anchor frame cross-entropy loss (0.3 * l_pos) against GT event center frame
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
sys.path.insert(0, str(T2S_DIR))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_t2s_synthex import T2SWithQwenProj, load_pooled_qwen  # noqa: E402
from model.pretrained.vqvae import vqvae as T2SVQVAE  # noqa: E402
from train_plugin_t2s_host import cache_t2s_endpoints, sample_t2s_with_plugin  # noqa: E402
from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from plugin import ExtremeAffinePlugin, parse_batch_intents, stft_1d  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
HOST_DIR = ROOT / "outputs" / "t2s_qwen_host"
KERNEL_NPZ = ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "t2s_qwen_plus_v31_posrefine"


def compute_pos_loss(addr_logits: torch.Tensor, meta: dict, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    """Cross-entropy supervising anchor frame logits inside each segment containing a GT event."""
    valid = meta["ev_valid"][indices]
    centers = meta["ev_center"][indices]
    losses = []
    for b in range(len(indices)):
        for j in range(valid.shape[1]):
            if not valid[b, j]:
                continue
            c = int(centers[b, j])
            seg = 0 if c < 42 else (1 if c < 85 else 2)
            tau_gt = int(np.clip(round(c / 4.0), 0, 32))
            losses.append(F.cross_entropy(addr_logits[b, seg].unsqueeze(0), torch.tensor([tau_gt], device=device)))
    if not losses:
        return torch.tensor(0.0, device=device)
    return torch.stack(losses).mean()


def compute_in_seg_loc_mae(gen: np.ndarray, meta: dict) -> dict:
    b_gt = meta["b_gt"]
    gen_res = np.abs(gen - b_gt)
    valid = meta["ev_valid"]
    centers = meta["ev_center"]
    errs = []
    for i in range(len(gen)):
        for j in range(valid.shape[1]):
            if not valid[i, j]:
                continue
            c = int(centers[i, j])
            seg = 0 if c < 42 else (1 if c < 85 else 2)
            s, e = [(0, 42), (42, 85), (85, 128)][seg]
            pred_c = s + int(np.argmax(gen_res[i, s:e]))
            errs.append(abs(pred_c - c))
    return {"in_seg_peak_loc_mae": float(np.mean(errs)), "in_seg_peak_loc_median": float(np.median(errs))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(HOST_DIR / "lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)

    dckpt = torch.load(HOST_DIR / "best_dit.pt", map_location=device, weights_only=False)
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(dckpt["model"])
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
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
        txt_in_dim=1024,
        kernel_pol=knpz["polarity"] if "polarity" in knpz else None,
        use_pos_refine=True,
    ).to(device)
    print(f"V3.1+PosRefine params: {sum(p.numel() for p in plugin.parameters() if p.requires_grad):,}", flush=True)

    x0_hats, t_cache, idx_cache = cache_t2s_endpoints(host, ae, tr_x, tr_pooled, t_ca, 2, device, steps=steps, cfg_scale=cfg_scale)
    intents_all = [parse_batch_intents([c], torch.device("cpu")) for c in tr_caps]
    has_ext_arr = np.array([int(d["g_txt"].item()) for d in intents_all], dtype=bool)
    keep = has_ext_arr[idx_cache.numpy()]
    x0_hats, t_cache, idx_cache = x0_hats[keep], t_cache[keep], idx_cache[keep]

    opt = torch.optim.AdamW(plugin.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)

    for ep in range(1, epochs + 1):
        plugin.train()
        losses, plosses = [], []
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

            l_pos = compute_pos_loss(out["addr_logits"], tr_meta, idx_np, device)

            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_peak + 0.5 * l_spec + 0.1 * l_consist + 0.5 * l_bg + 0.3 * l_pos
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            plosses.append(float(l_pos.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[PosRefine] epoch {ep:02d}/{epochs} loss={np.mean(losses):.4f} l_pos={np.mean(plosses):.4f}", flush=True)

    torch.save({"plugin": plugin.state_dict(), "bin_std": bin_std, "t_ca": t_ca}, OUT / "plugin.pt")

    res = {}
    for sp in ("test_id", "test_extreme"):
        caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
        meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        sp_pooled = load_pooled_qwen(sp)
        gen = sample_t2s_with_plugin(
            host, ae, plugin, caps, sp_pooled, q_sp["feats"], q_sp["masks"], t_ca, device,
            steps=steps, cfg_scale=cfg_scale, lock_mode="hard", t_lock=2, seed=0,
        )
        np.save(OUT / f"gen_{sp}.npy", gen)
        dist = eval_cttp_and_jftsd(gen, caps, device)
        accr = eval_accr(gen, meta, device)
        loc = compute_in_seg_loc_mae(gen, meta)
        res[sp] = {**dist, **accr, **loc}
        print(
            f"[PosRefine][{sp}] Loc-MAE={loc['in_seg_peak_loc_mae']:.2f} "
            f"CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} "
            f"ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f}",
            flush=True,
        )
    (OUT / "eval_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
