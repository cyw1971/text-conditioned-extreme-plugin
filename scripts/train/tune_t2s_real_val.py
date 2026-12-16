"""Strict val-only zero-retrain 3-axis sweep for T2S-Qwen3 across all 3 real-world datasets:
  - Calibrates cfg_scale in {1.0, 1.5} on val (avoiding cfg=3.0 amplitude blow-up)
  - Sweeps (t_on, feedback mode/AWFG, gain_scale kappa_g, mainlobe, clip>=0) on val (1,500)
  - Evaluates the single val winner once on test (1,000, seed=0) vs same-cfg_scale T2S Host.
"""

from __future__ import annotations

import json
import math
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
from plugin.stft_utils import N_FRAME, istft_1d, make_hann, stft_1d, zero_edge_imag
from run_pure_nonmorph_precip import add_ev_regime_to_meta, encode_qwen
from run_t2s_real_all import pool_qwen, sample_t2s_v0
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import SynthEXCTTP, tokenize_text
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_real_kfix_v1 import compute_window_extrinsic
from train_t2s_synthex import RectifiedFlow, T2SVQVAE, T2SWithQwenProj

OUT = ROOT / "outputs" / "t2s_real"


def make_gain_stamp(plugin: KernelFixLSIHPlugin, temp_k: float, kappa_g: float):
    def _stamp_wrap(f_frm, addr_scores, mask_1d, active_p, reg_p, pol_p, B, dev, reg_logits=None, win=None):
        hw = plugin.w_loc // 2
        logits = addr_scores + torch.log(mask_1d.clamp_min(1e-4))
        p_tau = F.one_hot(logits.argmax(dim=-1), num_classes=N_FRAME).to(logits.dtype)
        h_s = plugin.seg_mlp((f_frm * p_tau.unsqueeze(1)).sum(dim=-1))
        k_logits = plugin.kernel_logits(h_s)
        is_pos = (plugin.kernel_pol == 1).float().unsqueeze(0)
        pol_prior = pol_p.unsqueeze(1) * is_pos + (1.0 - pol_p.unsqueeze(1)) * (1.0 - is_pos)
        w_k = F.softmax((k_logits + torch.log(pol_prior.clamp_min(1e-4))) / temp_k, dim=-1)
        dt_s = 2.0 * torch.tanh(plugin.phase_head(h_s)).view(B, 1, 1)
        gamma_s = plugin._soft_gain(plugin.gain_head(h_s).squeeze(-1), reg_p, reg_logits) * kappa_g
        P_r = torch.einsum("bk,kfw->bfw", w_k, plugin.kernels_r)
        P_i = torch.einsum("bk,kfw->bfw", w_k, plugin.kernels_i)
        ang = -2.0 * math.pi * plugin.f_idx * dt_s / 32.0
        P_rot_r = P_r * torch.cos(ang) - P_i * torch.sin(ang)
        P_rot_i = P_r * torch.sin(ang) + P_i * torch.cos(ang)
        p_in = p_tau.unsqueeze(0)
        sr_u = F.conv_transpose1d(p_in, P_rot_r, padding=hw, groups=B).squeeze(0).view(B, plugin.n_freq_ev, N_FRAME)
        si_u = F.conv_transpose1d(p_in, P_rot_i, padding=hw, groups=B).squeeze(0).view(B, plugin.n_freq_ev, N_FRAME)
        canvas_u = torch.complex(
            torch.cat([torch.zeros(B, 2, N_FRAME, device=dev), sr_u], dim=1),
            zero_edge_imag(torch.cat([torch.zeros(B, 2, N_FRAME, device=dev), si_u], dim=1)),
        )
        pk_u = istft_1d(canvas_u, win).abs().amax(dim=1).clamp_min(0.15).view(B, 1, 1)
        scale = (gamma_s * active_p).view(B, 1, 1) / pk_u
        return sr_u * scale, si_u * scale, k_logits, w_k, dt_s.squeeze(-1).squeeze(-1), gamma_s, active_p, p_tau

    return _stamp_wrap


@torch.no_grad()
def sample_t2s_cfg(
    host, ae, plugin, pooled, qf_all, qm_all, device,
    cfg_scale: float, t_on: int, fb_mode: str, fb_param: float,
    kappa_g: float, tau_ext: float, mainlobe: bool,
    t_ext: int = 2, t_sub: int = 1, temp_k: float = 0.5, steps: int = 50, seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    rf = RectifiedFlow()
    host.eval(); ae.eval(); plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = tau_ext
    plugin.tau_sub = tau_ext
    win = make_hann(device)
    orig_stamp = plugin._stamp_one_kfix
    plugin._stamp_one_kfix = make_gain_stamp(plugin, temp_k, kappa_g)
    gens = []
    try:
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
                v_u = host(z_t, t_vec, None)
                v = v_u if cfg_scale == 1.0 else (v_u + cfg_scale * (host(z_t, t_vec, eb) - v_u))
                if cfg_scale == 1.0:
                    v = host(z_t, t_vec, eb)
                v_step = v

                if t_step_int <= t_on:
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

                    if (1.0 - t_rf) > 1e-3 and not (fb_mode == "fixed" and fb_param <= 0.0):
                        z1_tilde, _ = ae.encoder(x0_tilde)
                        v_eff = (z1_tilde - z_t) / max(1.0 - t_rf, 1e-3)
                        if fb_mode == "fixed":
                            alpha_fb = fb_param
                        else:
                            d = ((x0_tilde - x0_hat) ** 2).mean(dim=1, keepdim=True)
                            alpha_fb = (fb_param * (1.0 - torch.exp(-25.0 * d))).unsqueeze(-1).clamp(0.0, 1.0)
                        v_step = (1.0 - alpha_fb) * v + alpha_fb * v_eff
                z_t = rf.euler(z_t, v_step, 1.0 / steps)

            if x_final is None:
                x_final, _ = ae.decoder(z_t, length=128)
                if x_final.ndim == 1:
                    x_final = x_final.unsqueeze(0)
            gens.append(x_final.cpu().numpy())
    finally:
        plugin._stamp_one_kfix = orig_stamp
    return np.concatenate(gens, axis=0).astype(np.float32)


def score_3axis(r: dict, r0: dict) -> float:
    acf0, fid0 = max(r0["ACF-MAE"], 1e-6), max(r0["FID"], 1e-6)
    ext0, seg0, amp0 = max(r0["Ext-Hit"], 1e-6), max(r0["Seg-Acc"], 1e-6), max(r0["Amp-MAE"], 1e-6)
    accr0 = max(r0["ACCR-All"], 1e-6)
    a1 = -0.5 * ((r["ACF-MAE"] - acf0) / acf0 + (r["FID"] - fid0) / fid0)
    a2 = ((r["Ext-Hit"] - ext0) / ext0 + (r["Seg-Acc"] - seg0) / seg0 - (r["Amp-MAE"] - amp0) / amp0) / 3.0
    a3 = (r["ACCR-All"] - accr0) / accr0
    return float((a1 + a2 + a3) / 3.0)


def tune_domain(key: str, data_dir: Path, cache_dir: Path, kern_npz: Path, is_precip: bool, device: torch.device) -> dict:
    print(f"\n==================== T2S VAL TUNE [{key}] ====================", flush=True)
    save_dir = OUT / key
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
        va_meta, te_meta = dict(np.load(data_dir / "val_meta_gt.npz")), dict(np.load(data_dir / "test_meta_gt.npz"))
        max_len, c_va, c_te = 64, "val1500.pt", "test1k.pt"
    else:
        tr_meta = add_transport_regime(dict(np.load(data_dir / "train_meta_gt.npz")))
        va_meta, te_meta = dict(np.load(data_dir / "val_meta_gt.npz")), dict(np.load(data_dir / "test_meta_gt.npz"))
        max_len, c_va, c_te = 48, "val.pt", "test.pt"

    qf_va, qm_va = encode_qwen(va_caps, cache_dir / c_va, device, max_len=max_len)
    qf_te, qm_te = encode_qwen(te_caps, cache_dir / c_te, device, max_len=max_len)
    emb_va, emb_te = pool_qwen(qf_va, qm_va), pool_qwen(qf_te, qm_te)

    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(save_dir / "lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    ckpt = torch.load(save_dir / "best_dit.pt", map_location=device, weights_only=False)
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(ckpt["model"])
    host.eval()

    knpz = np.load(kern_npz)
    bs = compute_bin_std(tr_meta["r_gt"], device)
    kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)
    plug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug.load_state_dict(torch.load(save_dir / "lsih_kfix_t2s.pt", map_location=device, weights_only=False))
    plug.eval()

    # Evaluators (seed=0)
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    va_c_ids, va_c_m, _ = tokenize_text(va_caps, vocab=c_v)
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
    tr_gt, va_gt, te_gt = gt_fn(tr_meta), gt_fn(va_meta), gt_fn(te_meta)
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
    va_txt, te_txt = _etxt(va_c_ids, va_c_m), _etxt(te_c_ids, te_c_m)

    @torch.no_grad()
    def _eval(arr: np.ndarray, ref_arr: np.ndarray, meta_d: dict, gt_d: dict, txt_emb: np.ndarray, clip_zero: bool = False) -> dict:
        if clip_zero:
            raw = np.maximum(arr * sd + mu, 0.0)
            arr = (raw - mu) / sd
        gts = _ets(arr)
        cttp_s = float(np.mean(np.sum(gts * txt_emb, axis=1)) * 100.0)
        jftsd = float(frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, txt_emb], axis=1))))
        fid = float(frechet_distance(mu_t, cov_t, *stats(gts)))
        ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
        pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
        pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        accr = float(0.5 * ((pt == gt_d["seg_topo"]).mean() + (pr == gt_d["seg_reg"]).mean()))
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(ref_arr))))
        ex = compute_window_extrinsic(arr, meta_d["raw_ts"].astype(np.float32), meta_d, mu, sd, thr)
        return {"ACF-MAE": acf_m, "FID": fid, **ex, "CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr}

    # 1. Pick well-calibrated cfg_scale in {1.0, 1.5} on val (lowest FID among std <= 1.6)
    cfg_cands = {}
    for cs in (1.0, 1.5):
        v0_va = sample_t2s_v0(host, ae, emb_va, device, steps=50, cfg_scale=cs, seed=0)
        r0 = _eval(v0_va, va_x[:, :, 0], va_meta, va_gt, va_txt, False)
        cfg_cands[cs] = (float(v0_va.std()), r0)
        print(f"  [VAL Host cfg={cs:.1f}] std={v0_va.std():.3f} | ACF={r0['ACF-MAE']:.4f} FID={r0['FID']:.3f} Ext={r0['Ext-Hit']:.3f} Seg={r0['Seg-Acc']:.3f} Amp={r0['Amp-MAE']:.4f} J={r0['J-FTSD']:.3f} ACCR={r0['ACCR-All']:.4f}", flush=True)

    best_cs = min((1.0, 1.5), key=lambda c: cfg_cands[c][1]["FID"] + (10.0 if cfg_cands[c][0] > 1.8 else 0.0))
    r0_va = cfg_cands[best_cs][1]
    print(f"--> Selected calibrated cfg_scale={best_cs:.1f}", flush=True)

    # 2. 3-axis val sweep
    tau = 0.35 if is_precip else 0.25
    records = []
    for t_on in (12, 20):
        for fb_mode, fb_param in (("fixed", 0.0), ("fixed", 0.5), ("fixed", 1.0), ("awfg", 0.85)):
            for kg in (1.0, 1.3):
                cdict = {"cfg_scale": best_cs, "t_on": t_on, "fb_mode": fb_mode, "fb_param": fb_param, "kappa_g": kg, "mainlobe": False, "clip_zero": False}
                arr = sample_t2s_cfg(host, ae, plug, emb_va, qf_va, qm_va, device, best_cs, t_on, fb_mode, fb_param, kg, tau, False, seed=0)
                r = _eval(arr, va_x[:, :, 0], va_meta, va_gt, va_txt, False)
                sc = score_3axis(r, r0_va)
                records.append({"cfg": cdict, "metrics": r, "score3": sc})
                print(f"  [t={t_on:2d} {fb_mode:5s}_{fb_param:.2f} kg={kg:.1f}] S3={sc:+.4f} | ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} Ext={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    best_base = max(records, key=lambda x: x["score3"])["cfg"]
    # Test mainlobe and clip_zero on top val candidate
    for ml, cl in ((True, False), (False, True), (True, True)):
        cdict = {**best_base, "mainlobe": ml, "clip_zero": cl}
        arr = sample_t2s_cfg(host, ae, plug, emb_va, qf_va, qm_va, device, best_cs, best_base["t_on"], best_base["fb_mode"], best_base["fb_param"], best_base["kappa_g"], tau, ml, seed=0)
        r = _eval(arr, va_x[:, :, 0], va_meta, va_gt, va_txt, cl)
        sc = score_3axis(r, r0_va)
        records.append({"cfg": cdict, "metrics": r, "score3": sc})
        print(f"  [ml={int(ml)} clip={int(cl)}] S3={sc:+.4f} | ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} Ext={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    wcfg = max(records, key=lambda x: x["score3"])["cfg"]
    print(f"--> VAL WINNER [{key}]: {wcfg}", flush=True)

    # 3. Final one-shot test evaluation (same calibrated cfg_scale)
    v0_te = sample_t2s_v0(host, ae, emb_te, device, steps=50, cfg_scale=best_cs, seed=0)
    win_te = sample_t2s_cfg(host, ae, plug, emb_te, qf_te, qm_te, device, best_cs, wcfg["t_on"], wcfg["fb_mode"], wcfg["fb_param"], wcfg["kappa_g"], tau, wcfg["mainlobe"], seed=0)
    r_v0_te = _eval(v0_te, te_x[:, :, 0], te_meta, te_gt, te_txt, False)
    r_win_te = _eval(win_te, te_x[:, :, 0], te_meta, te_gt, te_txt, wcfg["clip_zero"])
    print(f"\n--- T2S-Qwen3 [{key}] TEST (cfg={best_cs:.1f}, seed=0) ---", flush=True)
    print(f"  [Host  ] ACF={r_v0_te['ACF-MAE']:.4f} FID={r_v0_te['FID']:.3f} Ext={r_v0_te['Ext-Hit']:.3f} Sub={r_v0_te['Sub-Comp']:.3f} dSev={r_v0_te['Delta-Sev']:+.3f} Seg={r_v0_te['Seg-Acc']:.3f} Amp={r_v0_te['Amp-MAE']:.4f} CTTP={r_v0_te['CTTP']:.2f} J={r_v0_te['J-FTSD']:.3f} ACCR={r_v0_te['ACCR-All']:.4f}", flush=True)
    print(f"  [Winner] ACF={r_win_te['ACF-MAE']:.4f} FID={r_win_te['FID']:.3f} Ext={r_win_te['Ext-Hit']:.3f} Sub={r_win_te['Sub-Comp']:.3f} dSev={r_win_te['Delta-Sev']:+.3f} Seg={r_win_te['Seg-Acc']:.3f} Amp={r_win_te['Amp-MAE']:.4f} CTTP={r_win_te['CTTP']:.2f} J={r_win_te['J-FTSD']:.3f} ACCR={r_win_te['ACCR-All']:.4f}", flush=True)

    return {"cfg_scale": best_cs, "val_records": records, "winner_cfg": wcfg, "test_host": r_v0_te, "test_winner": r_win_te}


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_json = OUT / "val_tuned_results.json"
    all_res = {}
    jobs = [
        ("traffic_18k", ROOT / "data" / "traffic-18k", ROOT / "data" / "traffic-18k" / "qwen_cache", ROOT / "outputs" / "traffic18k_kernels" / "unit_kernels_15x9.npz", False),
        ("hh_power_16k", ROOT / "data" / "hh-power-16k", ROOT / "data" / "hh-power-16k" / "qwen_cache", ROOT / "outputs" / "hh_power_kernels" / "unit_kernels_15x9.npz", False),
        ("precipitation_16k", ROOT / "data" / "trace-precip", ROOT / "data" / "trace-precip" / "qwen_cache_aug", ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz", True),
    ]
    for key, ddir, cdir, knpz, is_p in jobs:
        all_res[key] = tune_domain(key, ddir, cdir, knpz, is_p, device)
        out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
