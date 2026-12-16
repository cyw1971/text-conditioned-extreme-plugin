"""Train and evaluate T2S-Qwen3 (Flow Matching: LA-VAE + DiT + KernelFix) across ALL 3 real-world
datasets to complete the 2 paradigms x 4 domains matrix:
    1) traffic-18k        (Caltrans PeMS, thr=0.097)
    2) hh-power-16k       (UCI Energy,    thr=2.4905 kW)
    3) trace-precip (16k) (Hydrology,     thr=2.0 mm/hr)

Evaluates strict seed=0 on all 10 unified TCEP-Bench v1.0 metrics for:
    V0, fb_0.0 (no_fb), fb_1.0, fb_1.0 + MainLobe, fb_1.0 + clip>=0.
Saves checkpoints and incremental JSON to outputs/t2s_real/results.json.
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
for p in (
    str(ROOT / "src"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
    str(ROOT / "scripts" / "kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_tcep_bench import acf_vec
from eval_trace_tcep import extract_trace_targets
from eval_transport_cttp_accr import (
    TransportAttrEvaluator,
    extract_transport_targets,
    frechet_distance,
    stats,
)
from plugin.lsih import build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_pure_nonmorph_precip import add_ev_regime_to_meta, encode_qwen
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import SynthEXCTTP, tokenize_text
from train_lsih_kernel_fix import KernelFixLSIHPlugin, compute_kernel_topo_loss
from train_plugin import build_time_event_mask, compute_bin_std
from train_real_kfix_v1 import compute_window_extrinsic
from train_t2s_synthex import RectifiedFlow, T2SVQVAE, T2SWithQwenProj, train_lavae

OUT = ROOT / "outputs" / "t2s_real"


def pool_qwen(feats: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    return (feats * masks.unsqueeze(-1)).sum(dim=1) / masks.sum(dim=1, keepdim=True).clamp_min(1.0)


@torch.no_grad()
def encode_latents(ae: T2SVQVAE, arr: np.ndarray, device: torch.device) -> torch.Tensor:
    ae.eval()
    zs = []
    for i in range(0, len(arr), 256):
        xb = torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)
        z, _ = ae.encoder(xb)
        zs.append(z.cpu())
    return torch.cat(zs, dim=0)


def train_dit(tr_z: torch.Tensor, tr_emb: torch.Tensor, va_z: torch.Tensor, va_emb: torch.Tensor, device: torch.device, epochs: int = 60) -> T2SWithQwenProj:
    torch.manual_seed(0)
    rf = RectifiedFlow()
    model = T2SWithQwenProj(qwen_dim=int(tr_emb.shape[-1]), d_model=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr_loader = DataLoader(TensorDataset(tr_z, tr_emb), batch_size=128, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_z, va_emb), batch_size=128, shuffle=False)
    best_v = float("inf")
    best_sd = None
    for ep in range(1, epochs + 1):
        model.train()
        tl = []
        for zb, eb in tr_loader:
            zb, eb = zb.to(device), eb.to(device)
            t = torch.rand(zb.shape[0], device=device)
            noise = torch.randn_like(zb)
            zt = t.view(-1, 1, 1) * zb + (1.0 - t.view(-1, 1, 1)) * noise
            target = zb - noise
            drop = torch.rand(zb.shape[0], device=device) < 0.1
            eb_in = torch.where(drop.view(-1, 1), torch.zeros_like(eb), eb)
            pred = model(zt, t, eb_in)
            loss = F.mse_loss(pred, target)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl.append(float(loss.detach()))
        sched.step()
        model.eval()
        vl = []
        with torch.no_grad():
            for zb, eb in va_loader:
                zb, eb = zb.to(device), eb.to(device)
                t = torch.rand(zb.shape[0], device=device)
                noise = torch.randn_like(zb)
                zt = t.view(-1, 1, 1) * zb + (1.0 - t.view(-1, 1, 1)) * noise
                target = zb - noise
                vl.append(float(F.mse_loss(model(zt, t, eb), target)))
        vm = float(np.mean(vl))
        if vm < best_v:
            best_v = vm
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 15 == 0 or ep == 1 or ep == epochs:
            print(f"  [T2S-DiT] ep {ep:02d}/{epochs} tr={np.mean(tl):.4f} va={vm:.4f}", flush=True)
    model.load_state_dict(best_sd)
    model.eval()
    return model


@torch.no_grad()
def sample_t2s_v0(host: T2SWithQwenProj, ae: T2SVQVAE, pooled: torch.Tensor, device: torch.device, steps: int = 50, cfg_scale: float = 3.0, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    rf = RectifiedFlow()
    host.eval(); ae.eval()
    gens = []
    for i in range(0, len(pooled), 128):
        eb = pooled[i : i + 128].to(device)
        B = eb.shape[0]
        z_t = torch.randn((B, 64, 30), device=device)
        for j in range(steps):
            t_rf = j / float(steps)
            t_vec = torch.full((B,), t_rf, device=device)
            v_u = host(z_t, t_vec, None)
            v_c = host(z_t, t_vec, eb)
            z_t = rf.euler(z_t, v_u + cfg_scale * (v_c - v_u), 1.0 / steps)
        x_out, _ = ae.decoder(z_t, length=128)
        if x_out.ndim == 1:
            x_out = x_out.unsqueeze(0)
        gens.append(x_out.cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


@torch.no_grad()
def cache_t2s_endpoints(host: T2SWithQwenProj, ae: T2SVQVAE, tr_emb: torch.Tensor, device: torch.device, steps: int = 50, cfg_scale: float = 3.0, t_ca: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    rf = RectifiedFlow()
    host.eval(); ae.eval()
    n = len(tr_emb)
    x0_buf = torch.empty((n, 128), dtype=torch.float32)
    t_buf = torch.empty((n,), dtype=torch.long)
    for i in range(0, n, 128):
        eb = tr_emb[i : i + 128].to(device)
        B = eb.shape[0]
        target_steps = torch.randint(0, t_ca + 1, (B,), device=device)
        z_t = torch.randn((B, 64, 30), device=device)
        x0_pick = torch.zeros((B, 128), device=device)
        for j in range(steps):
            t_rf = j / float(steps)
            t_step_int = int(round((1.0 - t_rf) * steps))
            t_vec = torch.full((B,), t_rf, device=device)
            v_u = host(z_t, t_vec, None)
            v_c = host(z_t, t_vec, eb)
            v = v_u + cfg_scale * (v_c - v_u)
            hit = (target_steps == min(t_step_int, steps - 1))
            if hit.any():
                z1_hat = z_t[hit] + (1.0 - t_rf) * v[hit]
                xh, _ = ae.decoder(z1_hat, length=128)
                if xh.ndim == 1:
                    xh = xh.unsqueeze(0)
                x0_pick[hit] = xh
            z_t = rf.euler(z_t, v, 1.0 / steps)
        # Fallback for step 0 if not hit
        miss = target_steps == 0
        if miss.any():
            xh, _ = ae.decoder(z_t[miss], length=128)
            if xh.ndim == 1:
                xh = xh.unsqueeze(0)
            x0_pick[miss] = xh
        x0_buf[i : i + B] = x0_pick.cpu()
        t_buf[i : i + B] = target_steps.cpu()
    return x0_buf, t_buf


def train_kfix_t2s(plugin: KernelFixLSIHPlugin, x0_tr: torch.Tensor, t_tr: torch.Tensor, gt_x: np.ndarray, qf_tr: torch.Tensor, qm_tr: torch.Tensor, tr_meta: dict, device: torch.device, epochs: int = 20) -> None:
    torch.manual_seed(0)
    win = make_hann(device)
    n = len(gt_x)
    idx_all = torch.arange(n, dtype=torch.long)
    tgts = build_lsih_targets(tr_meta, np.arange(n), "segment", 3, 33, torch.device("cpu"))
    b_gt_t = torch.from_numpy(tr_meta["b_gt"].astype(np.float32))
    gt_t = torch.from_numpy(gt_x.astype(np.float32))

    ds = TensorDataset(
        idx_all, x0_tr, t_tr, gt_t, b_gt_t, qf_tr, qm_tr,
        tgts["g_gt"], tgts["a_gt"], tgts["r_gt"], tgts["p_gt"],
    )
    loader = DataLoader(ds, batch_size=128, shuffle=True)
    opt = torch.optim.AdamW(plugin.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(1, epochs + 1):
        plugin.train()
        ls, lts = [], []
        for idx_b, xb, tb, gb, bb, qf, qm, g_gt, a_gt, r_gt, p_gt in loader:
            idx_np = idx_b.numpy()
            xb, tb, gb, bb, qf, qm = xb.to(device), tb.to(device), gb.to(device), bb.to(device), qf.to(device), qm.to(device)
            g_gt, a_gt, r_gt, p_gt = g_gt.to(device), a_gt.to(device), r_gt.to(device), p_gt.to(device)
            out = plugin(xb, tb, qf, qm)
            ip = out["intent_pred"]
            l_int = lsih_intent_loss(ip, {"g_gt": g_gt, "a_gt": a_gt, "r_gt": r_gt, "p_gt": p_gt})
            S_gt = stft_1d(gb, win)
            S_b = stft_1d(bb, win)
            Y_ev = out["Y_ev"]
            diff = Y_ev - S_gt[:, 2:, :]
            loss_spec = (diff.real ** 2 + diff.imag ** 2).mean()
            Y_full = torch.complex(
                torch.cat([S_b[:, :2, :].real, Y_ev.real], dim=1),
                zero_edge_imag(torch.cat([S_b[:, :2, :].imag, Y_ev.imag], dim=1)),
            )
            x_rec = istft_1d(Y_full, win)
            loss_wav = F.smooth_l1_loss(x_rec, gb)
            l_topo = compute_kernel_topo_loss(out["k_logits"], plugin.kernel_topo, tr_meta, idx_np, device)
            loss = loss_spec + 0.5 * loss_wav + 0.5 * l_int + 0.5 * l_topo
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            ls.append(float(loss.detach()))
            lts.append(float(l_topo.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"  [T2S-KFix] ep {ep:02d}/{epochs} loss={np.mean(ls):.4f} l_topo={np.mean(lts):.4f}", flush=True)
    plugin.eval()


@torch.no_grad()
def sample_t2s_kfix(host, ae, plugin, pooled, qf_all, qm_all, device, alpha_fb: float = 1.0, mainlobe: bool = False, t_ext: int = 2, t_sub: int = 1, tau_ext: float = 0.25, t_ca: int = 20, steps: int = 50, cfg_scale: float = 3.0, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    rf = RectifiedFlow()
    host.eval(); ae.eval(); plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = tau_ext
    plugin.tau_sub = tau_ext
    win = make_hann(device)
    gens = []
    for i in range(0, len(pooled), 128):
        eb = pooled[i : i + 128].to(device)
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
                is_ext_seg = (rp[:, :, 2] >= tau_ext).float() * ip["active_prob"]
                is_sub_seg = ((rp[:, :, 1] >= tau_ext) & (rp[:, :, 2] < tau_ext)).float() * ip["active_prob"]
                ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                g_b = ip["g_txt_prob"].view(B, 1)
                lock_mask = torch.maximum(
                    (ext_f >= 0.3).float() * float(t_step_int <= t_ext),
                    (sub_f >= 0.3).float() * float(t_step_int <= t_sub),
                ).unsqueeze(1)
                M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)
                E_cur = out["Y_ev"]
                E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                Y_full = torch.complex(
                    torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                    zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                )
                x0_tilde = istft_1d(Y_full, win)
                if mainlobe:
                    delta = x0_tilde - x0_hat
                    pk = delta.gather(1, delta.abs().argmax(dim=1, keepdim=True))
                    sgn = torch.where(pk >= 0, torch.ones_like(pk), -torch.ones_like(pk))
                    x0_tilde = x0_hat + sgn * torch.clamp(sgn * delta, min=0.0)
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


def run_one_domain(key: str, data_dir: Path, cache_dir: Path, kern_npz: Path, is_precip: bool, device: torch.device) -> dict:
    print(f"\n==================== T2S-Qwen3 [{key}] ====================", flush=True)
    save_dir = OUT / key
    save_dir.mkdir(parents=True, exist_ok=True)
    info = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])

    tr_x = np.load(data_dir / "train_ts.npy").astype(np.float32)
    va_x = np.load(data_dir / "val_ts.npy").astype(np.float32)
    te_x = np.load(data_dir / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(data_dir / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(data_dir / "val_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(data_dir / "test_text_caps.npy", allow_pickle=True)]
    if is_precip:
        tr_meta = add_ev_regime_to_meta(dict(np.load(data_dir / "train_meta_gt.npz")))
        va_meta = dict(np.load(data_dir / "val_meta_gt.npz"))
        te_meta = dict(np.load(data_dir / "test_meta_gt.npz"))
        max_len, c_tr, c_va, c_te = 64, "train16k.pt", "val1500.pt", "test1k.pt"
    else:
        tr_meta = add_transport_regime(dict(np.load(data_dir / "train_meta_gt.npz")))
        va_meta = dict(np.load(data_dir / "val_meta_gt.npz"))
        te_meta = dict(np.load(data_dir / "test_meta_gt.npz"))
        max_len, c_tr, c_va, c_te = 48, "train.pt", "val.pt", "test.pt"

    qf_tr, qm_tr = encode_qwen(tr_caps, cache_dir / c_tr, device, max_len=max_len)
    qf_va, qm_va = encode_qwen(va_caps, cache_dir / c_va, device, max_len=max_len)
    qf_te, qm_te = encode_qwen(te_caps, cache_dir / c_te, device, max_len=max_len)
    emb_tr = pool_qwen(qf_tr, qm_tr)
    emb_va = pool_qwen(qf_va, qm_va)
    emb_te = pool_qwen(qf_te, qm_te)

    # 1. LA-VAE
    ae_pt = save_dir / "lavae.pt"
    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    if ae_pt.is_file():
        ae = T2SVQVAE(cfg).to(device)
        ae.load_state_dict(torch.load(ae_pt, map_location=device, weights_only=False))
        ae.eval()
        print(f"Loaded cached LA-VAE: {ae_pt}", flush=True)
    else:
        ae = train_lavae(tr_x[:, :, 0], va_x[:, :, 0], device, epochs=25)
        torch.save(ae.state_dict(), ae_pt)

    # 2. T2S DiT host
    dit_pt = save_dir / "best_dit.pt"
    if dit_pt.is_file():
        ckpt = torch.load(dit_pt, map_location=device, weights_only=False)
        host = T2SWithQwenProj(qwen_dim=int(emb_tr.shape[-1]), d_model=128).to(device)
        host.load_state_dict(ckpt["model"])
        host.eval()
        print(f"Loaded cached DiT: {dit_pt}", flush=True)
    else:
        tr_z = encode_latents(ae, tr_x[:, :, 0], device)
        va_z = encode_latents(ae, va_x[:, :, 0], device)
        host = train_dit(tr_z, emb_tr, va_z, emb_va, device, epochs=60)
        torch.save({"model": host.state_dict(), "steps": 50, "cfg_scale": 3.0}, dit_pt)

    # 3. KernelFix plugin
    knpz = np.load(kern_npz)
    bs = compute_bin_std(tr_meta["r_gt"], device)
    kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)
    plug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug_pt = save_dir / "lsih_kfix_t2s.pt"
    if plug_pt.is_file():
        plug.load_state_dict(torch.load(plug_pt, map_location=device, weights_only=False))
        plug.eval()
        print(f"Loaded cached plugin: {plug_pt}", flush=True)
    else:
        print("Caching T2S endpoints (1x, t<=20)...", flush=True)
        x0_tr, t_tr = cache_t2s_endpoints(host, ae, emb_tr, device, steps=50, cfg_scale=3.0, t_ca=20)
        train_kfix_t2s(plug, x0_tr, t_tr, tr_x[:, :, 0], qf_tr, qm_tr, tr_meta, device, epochs=20)
        torch.save(plug.state_dict(), plug_pt)

    # 4. Evaluators (seed=0)
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(15):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=256, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    gt_fn = extract_trace_targets if is_precip else extract_transport_targets
    tr_gt, te_gt = gt_fn(tr_meta), gt_fn(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(18):
        attr.train()
        for xb, tb, rb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True):
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    @torch.no_grad()
    def _ets(arr):
        return np.concatenate([cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(arr), 256)], axis=0)

    @torch.no_grad()
    def _etxt(ids, mask):
        return np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)

    ref_ts, ref_txt = _ets(tr_x[:, :, 0]), _etxt(c_ids, c_m)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    mu_t, cov_t = stats(ref_ts)
    te_txt = _etxt(te_c_ids, te_c_m)

    @torch.no_grad()
    def _eval(arr: np.ndarray, clip_zero: bool = False) -> dict:
        if clip_zero:
            raw = np.maximum(arr * sd + mu, 0.0)
            arr = (raw - mu) / sd
        gts = _ets(arr)
        cttp_s = float(np.mean(np.sum(gts * te_txt, axis=1)) * 100.0)
        jftsd = float(frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, te_txt], axis=1))))
        fid = float(frechet_distance(mu_t, cov_t, *stats(gts)))
        ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
        pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
        pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        accr = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == te_gt["seg_reg"]).mean()))
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x[:, :, 0]))))
        ex = compute_window_extrinsic(arr, te_meta["raw_ts"].astype(np.float32), te_meta, mu, sd, thr)
        return {"ACF-MAE": acf_m, "FID": fid, **ex, "CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr}

    # 5. Evaluate test (1,000, seed=0)
    tau = 0.35 if is_precip else 0.25
    v0 = sample_t2s_v0(host, ae, emb_te, device, seed=0)
    fb0 = sample_t2s_kfix(host, ae, plug, emb_te, qf_te, qm_te, device, alpha_fb=0.0, mainlobe=False, tau_ext=tau, seed=0)
    fb1 = sample_t2s_kfix(host, ae, plug, emb_te, qf_te, qm_te, device, alpha_fb=1.0, mainlobe=False, tau_ext=tau, seed=0)
    fb1_ml = sample_t2s_kfix(host, ae, plug, emb_te, qf_te, qm_te, device, alpha_fb=1.0, mainlobe=True, tau_ext=tau, seed=0)

    res = {
        "V0": _eval(v0, False),
        "fb_0.0": _eval(fb0, False),
        "fb_1.0": _eval(fb1, False),
        "fb_1.0_clip0": _eval(fb1, True),
        "fb_1.0_mainlobe": _eval(fb1_ml, False),
    }
    print(f"\n--- T2S-Qwen3 [{key}] TEST (1,000, seed=0) ---", flush=True)
    for tag, r in res.items():
        print(f"  [{tag:15s}] ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} Ext={r['Ext-Hit']:.3f} Sub={r['Sub-Comp']:.3f} dSev={r['Delta-Sev']:+.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_json = OUT / "results.json"
    all_res = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}

    jobs = [
        ("traffic_18k", ROOT / "data" / "traffic-18k", ROOT / "data" / "traffic-18k" / "qwen_cache", ROOT / "outputs" / "traffic18k_kernels" / "unit_kernels_15x9.npz", False),
        ("hh_power_16k", ROOT / "data" / "hh-power-16k", ROOT / "data" / "hh-power-16k" / "qwen_cache", ROOT / "outputs" / "hh_power_kernels" / "unit_kernels_15x9.npz", False),
        ("precipitation_16k", ROOT / "data" / "trace-precip", ROOT / "data" / "trace-precip" / "qwen_cache_aug", ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz", True),
    ]
    for key, ddir, cdir, knpz, is_p in jobs:
        all_res[key] = run_one_domain(key, ddir, cdir, knpz, is_p, device)
        out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        print(f"Saved incremental results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
