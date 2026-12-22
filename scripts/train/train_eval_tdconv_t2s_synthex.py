"""Train and evaluate Baseline TD-Conv (1D Time-Domain Residual Conv Plug-in)
on T2S (Flow Matching) across all 4 SynthExt splits x 3 seeds (0, 7, 42).

Uses the exact same frozen T2S host, latent-AWFG write-back, LSIH intent head,
parameter budget (264K), and training objective as SpecEX, operating purely in
the 1D time domain without STFT spectral decoupling.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
for p in (
    str(T2S_DIR),
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_tcep_bench_v1 import compute_extrinsic_physics
from model.backbone.rectified_flow import RectifiedFlow
from plugin.lsih import build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import N_FRAME
from run_synthex_unified_both import cache_t2s_endpoints, eval_arr
from train_eval_tdconv_synthex import TDConvPlugin
from train_plugin import build_time_event_mask
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj, load_pooled_qwen

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT_DIR = ROOT / "outputs" / "tdconv_baseline"
OUT_JSON = ROOT / "outputs" / "synthex_tdconv_t2s_3seed.json"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")
SEEDS = [0, 7, 42]
METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Extreme-Hit", "ACCR-Seg", "Amp-MAE")


@torch.no_grad()
def sample_t2s_tdconv(
    host: T2SWithQwenProj,
    ae: T2SVQVAE,
    plugin: TDConvPlugin,
    pooled_emb: torch.Tensor,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    steps: int,
    cfg_scale: float,
    t_on: int,
    device: torch.device,
    lam: float = 1.0,
    k_scale: float = 5.0,
    seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval(); ae.eval(); plugin.eval()
    rf = RectifiedFlow()
    gens = []

    for i in range(0, len(pooled_emb), 128):
        eb = pooled_emb[i : i + 128].to(device)
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = eb.shape[0]
        z_t = torch.randn((B, 64, 30), device=device)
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
                x0_tilde = plugin(x0_hat, t_idx, qf, qm)["x0_tilde"]
                if (1.0 - t_rf) > 1e-3:
                    z1_tilde, _ = ae.encoder(x0_tilde)
                    v_eff = (z1_tilde - z_t) / max(1.0 - t_rf, 1e-3)
                    err = ((z1_tilde - z1_hat) ** 2).mean(dim=(1, 2))
                    gamma = (lam * torch.exp(-k_scale * err)).view(B, 1, 1)
                    v_step = (1.0 - gamma) * v + gamma * v_eff
                x_final = x0_tilde
            z_t = rf.euler(z_t, v_step, 1.0 / steps)

        if x_final is None:
            x_final, _ = ae.decoder(z_t, length=128)
            if x_final.ndim == 1:
                x_final = x_final.unsqueeze(0)
        gens.append(x_final.cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    np.random.seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tr_x = np.squeeze(np.load(DATA / "train_ts.npy")).astype(np.float32)
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)

    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(ROOT / "outputs/t2s_qwen_host/lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)

    dckpt = torch.load(ROOT / "outputs/t2s_qwen_host/best_dit.pt", map_location=device, weights_only=False)
    thost = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    thost.load_state_dict(dckpt["model"])
    thost.eval()
    for p in thost.parameters():
        p.requires_grad_(False)
    steps = int(dckpt.get("steps", 50))
    cfg_scale = float(dckpt.get("cfg_scale", 3.0))

    plugin = TDConvPlugin(txt_in_dim=int(q_tr["feats"].shape[-1]), d_model=64, n_steps=steps, n_segments=3).to(device)
    tr_pooled = load_pooled_qwen("train")
    print("Caching frozen T2S endpoints (t_ca=20, 1x)...", flush=True)
    x0_hats, t_cache, idx_cache = cache_t2s_endpoints(thost, ae, tr_x, tr_pooled, 20, 1, device, steps=steps, cfg_scale=cfg_scale)

    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)

    for ep in range(1, 21):
        plugin.train()
        tot_l = []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b.to(device), t_b.to(device), q_tr["feats"][idx_np].to(device), q_tr["masks"][idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_bg + 0.5 * l_int
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[T2S TD-Conv] ep {ep:02d}/20 loss={np.mean(tot_l):.4f}", flush=True)

    torch.save(plugin.state_dict(), OUT_DIR / "tdconv_t2s_plugin.pt")

    summary = {}
    for sp in SPLITS:
        qc_te = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        sp_pooled = load_pooled_qwen(sp)
        gt_sp = np.squeeze(np.load(DATA / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        per_seed = []
        for s in SEEDS:
            arr = sample_t2s_tdconv(thost, ae, plugin, sp_pooled, qc_te["feats"], qc_te["masks"], steps, cfg_scale, 30, device, lam=1.0, k_scale=5.0, seed=s)
            r = eval_arr(arr, sp, device)
            ex = compute_extrinsic_physics(arr, gt_sp, meta_sp)
            r["Amp-MAE"] = float(ex["Amp-MAE"])
            per_seed.append({m: float(r[m]) for m in METRICS})
        m = {k: float(np.mean([d[k] for d in per_seed])) for k in METRICS}
        sd = {k: float(np.std([d[k] for d in per_seed], ddof=0)) for k in METRICS}
        summary[sp] = {"per_seed": per_seed, "mean": m, "std": sd}
        print(
            f"[{sp:14s}] CTTP={m['CTTP']:.2f}±{sd['CTTP']:.2f} | "
            f"J={m['J-FTSD']:.3f}±{sd['J-FTSD']:.3f} | "
            f"ACCR={m['ACCR-All']:.4f}±{sd['ACCR-All']:.4f} | "
            f"Ext={m['Extreme-Hit']:.3f}±{sd['Extreme-Hit']:.3f} | "
            f"Seg={m['ACCR-Seg']:.3f}±{sd['ACCR-Seg']:.3f} | "
            f"Amp={m['Amp-MAE']:.3f}±{sd['Amp-MAE']:.3f}",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
