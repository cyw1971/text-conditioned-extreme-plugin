"""Train T2S KernelFix with 2x endpoint cache (40k pairs) & stronger l_topo to reach l_topo <= 0.10.

Evaluates all 4 Synth-EX splits across no_fb, fb_0.5, fb_1.0 at seed=0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
sys.path.insert(0, str(T2S_DIR))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_t2s_synthex import T2SWithQwenProj, load_pooled_qwen  # noqa: E402
from model.pretrained.vqvae import vqvae as T2SVQVAE  # noqa: E402

from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME, stft_1d  # noqa: E402
from test_t2s_zt_feedback import eval_arr, sample_t2s_diff_lock_fb  # noqa: E402
from train_lsih_kernel_fix import KernelFixLSIHPlugin, compute_kernel_topo_loss  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_plugin_t2s_host import cache_t2s_endpoints  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT = ROOT / "outputs" / "t2s_kfix_2x"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_x = np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32)
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(ROOT / "outputs/t2s_qwen_host/lavae.pt", map_location=device, weights_only=False))
    for p in ae.parameters():
        p.requires_grad_(False)
    ae.eval()

    dckpt = torch.load(ROOT / "outputs/t2s_qwen_host/best_dit.pt", map_location=device, weights_only=False)
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(dckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()
    steps = int(dckpt.get("steps", 50))
    cfg_scale = float(dckpt.get("cfg_scale", 3.0))

    torch.manual_seed(0)
    plug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=steps, mode="segment", n_segments=3,
    ).to(device)

    tr_pooled = load_pooled_qwen("train")
    print("Caching frozen T2S endpoints (t_ca=20, 2x = 40k pairs)...", flush=True)
    x0_hats, t_cache, idx_cache = cache_t2s_endpoints(host, ae, tr_x, tr_pooled, 20, 2, device, steps=steps, cfg_scale=cfg_scale)
    print(f"Cached {len(x0_hats)} pairs.", flush=True)

    epochs = 30
    opt = torch.optim.AdamW(plug.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)

    for ep in range(1, epochs + 1):
        plug.train()
        tot_l, tp_l = [], []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plug(xh_b.to(device), t_b.to(device), q_tr["feats"][idx_np].to(device), q_tr["masks"][idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            l_topo = compute_kernel_topo_loss(out["k_logits"], plug.kernel_topo, tr_meta, idx_np, device)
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
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int + 0.8 * l_topo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plug.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
            tp_l.append(float(l_topo.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"[T2S-KFix-2x] ep {ep:02d}/{epochs} loss={np.mean(tot_l):.4f} l_topo={np.mean(tp_l):.4f}", flush=True)

    torch.save(plug.state_dict(), OUT / "lsih_kfix_t2s_2x.pt")

    res = {}
    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        sp_pooled = load_pooled_qwen(sp)
        t0 = np.load(ROOT / f"outputs/t2s_qwen_host/gen_{sp}.npy").astype(np.float32)
        r0 = eval_arr(t0, sp, device)
        print(f"\n=== T2S-2x [{sp}] ===", flush=True)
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
