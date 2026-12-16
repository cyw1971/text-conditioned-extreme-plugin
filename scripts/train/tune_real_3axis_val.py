"""Strict val-only zero-retrain three-axis sweep for Precipitation (16k) and Traffic-18k.

Uses balanced relative-to-V0 three-axis score:
    Axis1 = -0.5 * ((ACF - ACF0)/ACF0 + (FID - FID0)/FID0)
    Axis2 = ((ExtW - ExtW0)/ExtW0 + (Seg - Seg0)/Seg0 - (Amp - Amp0)/Amp0) / 3.0
    Axis3 = (ACCR - ACCR0)/ACCR0
    Score3 = (Axis1 + Axis2 + Axis3) / 3.0

Also tracks Guarded Winner: among configs with ACF <= 1.05*ACF0 and FID <= 1.10*FID0,
maximizes 0.5 * (Axis2 + Axis3).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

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
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import SynthEXCTTP, tokenize_text
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen
from train_real_kfix_v1 import compute_window_extrinsic
from train_verbalts_host import SynthEXVerbalTS

OUT = ROOT / "outputs" / "real_3axis_val_tune"


def make_stamp_wrapper(plugin: KernelFixLSIHPlugin, temp_k: float, gain_scale: float):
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
        gamma_s = plugin._soft_gain(plugin.gain_head(h_s).squeeze(-1), reg_p, reg_logits) * gain_scale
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
def _ddim_sample_with_plugin(
    host,
    plugin: KernelFixLSIHPlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    device: torch.device,
    is_qwen_host: bool,
    caps: list[str] | None,
    vocab: dict[str, int] | None,
    tau_ext: float,
    t_ext: int,
    t_sub: int,
    sub_scale: float,
    temp_k: float,
    gain_scale: float,
    is_determin: bool,
    t_ca: int = 20,
    seed: int = 0,
    mainlobe: bool = False,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = tau_ext
    plugin.tau_sub = tau_ext
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)
    if not is_qwen_host:
        ids_all, mask_all, _ = tokenize_text(caps, vocab=vocab)

    orig_stamp = plugin._stamp_one_kfix
    plugin._stamp_one_kfix = make_stamp_wrapper(plugin, temp_k, gain_scale)
    gens = []
    try:
        for i in range(0, len(qf_all), 128):
            qf = qf_all[i : i + 128].to(device)
            qm = qm_all[i : i + 128].to(device)
            B = qf.shape[0]
            tp = tp_single.unsqueeze(0).expand(B, -1)
            if is_qwen_host:
                tokens, pad = host.attr_en(qf, qm)
            else:
                ib = torch.from_numpy(ids_all[i : i + 128]).to(device)
                mb = torch.from_numpy(mask_all[i : i + 128]).to(device)
                tokens, pad = host.attr_en(ib, mb)

            x = torch.randn((B, 1, 128), device=device)
            x_bg = None
            E_prev = None
            for step in range(host.generator.num_steps - 1, -1, -1):
                noise = torch.randn_like(x)
                t = torch.full((B,), step, device=device, dtype=torch.long)
                attr_emb = host.cond_projector(tokens, t, pad)
                pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
                x0_hat = ddim.predict_x0(x, pred_noise, t)[:, 0, :]
                if step <= t_ca:
                    if x_bg is None:
                        x_bg = x.clone()
                    pn_bg, _ = host.generator.predict_noise(x_bg, tp, attr_emb, t)
                    x0_bg = ddim.predict_x0(x_bg, pn_bg, t)[:, 0, :]
                    x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=is_determin)
                    out = plugin(x0_hat, t, qf, qm)
                    ip = out["intent_pred"]
                    smasks = ip["seg_frame_masks"]
                    rp = ip["regime_probs"]
                    is_ext_seg = (rp[:, :, 2] >= tau_ext).float() * ip["active_prob"]
                    is_sub_seg = ((rp[:, :, 1] >= tau_ext) & (rp[:, :, 2] < tau_ext)).float() * ip["active_prob"]
                    ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                    sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                    g_b = ip["g_txt_prob"].view(B, 1)
                    lock_mask = torch.maximum(
                        (ext_f >= 0.3).float() * float(step <= t_ext),
                        (sub_f >= 0.3).float() * float(step <= t_sub),
                    ).unsqueeze(1)
                    soft_m = torch.maximum(ext_f, sub_scale * sub_f) if sub_scale < 1.0 else ip["frame_mask"]
                    M_spec = (soft_m * g_b).clamp(0.0, 1.0).unsqueeze(1)
                    S_bg = stft_1d(x0_bg, win)
                    E_cur = out["Y_ev"]
                    E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                    Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                    Y_full = torch.complex(
                        torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                        zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                    )
                    x0_tilde = istft_1d(Y_full, win)
                    if mainlobe:
                        delta = x0_tilde - x0_bg
                        pk = delta.gather(1, delta.abs().argmax(dim=1, keepdim=True))
                        sgn = torch.where(pk >= 0, torch.ones_like(pk), -torch.ones_like(pk))
                        x0_tilde = x0_bg + sgn * torch.clamp(sgn * delta, min=0.0)
                    E_prev = Y_ev
                    if step == 0:
                        x = x0_tilde.unsqueeze(1)
                        continue
                    ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                    omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                    eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                    x = ddim.reverse(x, eff_noise, t, noise, is_determin=is_determin)
                else:
                    x = ddim.reverse(x, pred_noise, t, noise, is_determin=is_determin)
            gens.append(x[:, 0, :].cpu().numpy())
    finally:
        plugin._stamp_one_kfix = orig_stamp
    return np.concatenate(gens, axis=0).astype(np.float32)


@torch.no_grad()
def _ddim_sample_v0(host, qf_all, qm_all, device, is_qwen_host: bool, caps, vocab, is_determin: bool, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    ddim = host.generator.ddim
    tp_s = torch.arange(128, dtype=torch.float32, device=device)
    if not is_qwen_host:
        ids_all, mask_all, _ = tokenize_text(caps, vocab=vocab)
    n = len(qf_all)
    gs = []
    for i in range(0, n, 128):
        if is_qwen_host:
            qb, mb = qf_all[i : i + 128].to(device), qm_all[i : i + 128].to(device)
            tokens, pad = host.attr_en(qb, mb)
            B = qb.shape[0]
        else:
            ib = torch.from_numpy(ids_all[i : i + 128]).to(device)
            mb = torch.from_numpy(mask_all[i : i + 128]).to(device)
            tokens, pad = host.attr_en(ib, mb)
            B = ib.shape[0]
        tp = tp_s.unsqueeze(0).expand(B, -1)
        x = torch.randn((B, 1, 128), device=device)
        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x = ddim.reverse(x, pred_noise, t, noise, is_determin=is_determin)
        gs.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gs, axis=0).astype(np.float32)


def score_3axis(r: dict, r0: dict) -> dict:
    acf0, fid0 = max(r0["ACF-MAE"], 1e-6), max(r0["FID"], 1e-6)
    ext0, seg0, amp0 = max(r0["Ext-Hit"], 1e-6), max(r0["Seg-Acc"], 1e-6), max(r0["Amp-MAE"], 1e-6)
    accr0 = max(r0["ACCR-All"], 1e-6)

    a1 = -0.5 * ((r["ACF-MAE"] - acf0) / acf0 + (r["FID"] - fid0) / fid0)
    a2 = ((r["Ext-Hit"] - ext0) / ext0 + (r["Seg-Acc"] - seg0) / seg0 - (r["Amp-MAE"] - amp0) / amp0) / 3.0
    a3 = (r["ACCR-All"] - accr0) / accr0
    s3 = (a1 + a2 + a3) / 3.0
    guard_ok = (r["ACF-MAE"] <= 1.05 * acf0) and (r["FID"] <= 1.10 * fid0)
    return {
        "Axis1": float(a1),
        "Axis2": float(a2),
        "Axis3": float(a3),
        "Score3": float(s3),
        "GuardOK": bool(guard_ok),
        "GuardScore": float(0.5 * (a2 + a3)),
    }


def train_evaluators(tr_x, tr_caps, va_caps, te_caps, tr_gt, device):
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    va_c_ids, va_c_m, _ = tokenize_text(va_caps, vocab=c_v)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(15):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=256, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(18):
        attr.train()
        for xb, tb, rb in DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True):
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

    ref_ts, ref_txt = _ets(tr_x), _etxt(c_ids, c_m)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    mu_t, cov_t = stats(ref_ts)
    va_txt = _etxt(va_c_ids, va_c_m)
    te_txt = _etxt(te_c_ids, te_c_m)
    return attr, _ets, mu_j, cov_j, mu_t, cov_t, va_txt, te_txt


def make_eval_fn(attr, _ets, mu_j, cov_j, mu_t, cov_t, mu, sd, thr, device):
    @torch.no_grad()
    def _eval(arr: np.ndarray, gt_arr: np.ndarray, meta_d: dict, gt_d: dict, txt_emb: np.ndarray, clip_zero: bool = False):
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
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(gt_arr))))
        ex = compute_window_extrinsic(arr, meta_d["raw_ts"].astype(np.float32), meta_d, mu, sd, thr)
        return {"ACF-MAE": acf_m, "FID": fid, **ex, "CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr}
    return _eval


def run_mainlobe_only(name, key, eval_fn, sample_fn, sample_v0_fn, va_ref, va_meta, va_gt, va_txt, te_ref, te_meta, te_gt, te_txt, allow_clip_zero):
    """Take the saved val-tuned winner and test main-lobe projection on/off (val-selected, one-shot test)."""
    prev = json.loads((OUT / "results.json").read_text(encoding="utf-8"))[key]
    base_cfg = prev["winner_balanced_cfg"]
    print(f"\n==================== {name} (main-lobe) ====================\nbase cfg: {base_cfg}", flush=True)
    v0_va = eval_fn(sample_v0_fn("val"), va_ref, va_meta, va_gt, va_txt, clip_zero=False)
    variants = []
    for ml in (False, True):
        for clip in ((False, True) if allow_clip_zero else (False,)):
            cfg = {**base_cfg, "mainlobe": ml, "clip_zero": clip}
            r = eval_fn(sample_fn("val", cfg), va_ref, va_meta, va_gt, va_txt, clip_zero=clip)
            sc = score_3axis(r, v0_va)
            variants.append({"cfg": cfg, "metrics": r, "score": sc})
            print(f"  [val ml={int(ml)} clip={int(clip)}] S3={sc['Score3']:+.4f} (A1={sc['Axis1']:+.3f} A2={sc['Axis2']:+.3f} A3={sc['Axis3']:+.3f}) | ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} ExtW={r['Ext-Hit']:.3f} SubW={r['Sub-Comp']:.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} ACCR={r['ACCR-All']:.4f}", flush=True)
    best_ml = max([v for v in variants if v["cfg"]["mainlobe"]], key=lambda v: v["score"]["Score3"])
    v0_te = eval_fn(sample_v0_fn("test"), te_ref, te_meta, te_gt, te_txt, clip_zero=False)
    out = {"val_variants": variants, "test_v0": v0_te}
    print(f"\n--- {name} TEST ---", flush=True)
    print(f"  [V0        ] ACF={v0_te['ACF-MAE']:.4f} FID={v0_te['FID']:.3f} ExtW={v0_te['Ext-Hit']:.3f} SubW={v0_te['Sub-Comp']:.3f} dSev={v0_te['Delta-Sev']:+.3f} Seg={v0_te['Seg-Acc']:.3f} Amp={v0_te['Amp-MAE']:.4f} CTTP={v0_te['CTTP']:.2f} J={v0_te['J-FTSD']:.3f} ACCR={v0_te['ACCR-All']:.4f}", flush=True)
    for tag, cfg in (
        ("prev_best", {**base_cfg, "mainlobe": False}),
        ("mainlobe", best_ml["cfg"]),
    ):
        r = eval_fn(sample_fn("test", cfg), te_ref, te_meta, te_gt, te_txt, clip_zero=cfg["clip_zero"])
        out[f"test_{tag}"] = r
        out[f"cfg_{tag}"] = cfg
        print(f"  [{tag:10s}] ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} ExtW={r['Ext-Hit']:.3f} SubW={r['Sub-Comp']:.3f} dSev={r['Delta-Sev']:+.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}  cfg ml={int(cfg['mainlobe'])} clip={int(cfg['clip_zero'])}", flush=True)
    return out


def run_dataset(name, eval_fn, sample_fn, sample_v0_fn, va_ref, va_meta, va_gt, va_txt, te_ref, te_meta, te_gt, te_txt, allow_clip_zero):
    print(f"\n==================== {name} ====================", flush=True)
    v0_va = eval_fn(sample_v0_fn("val"), va_ref, va_meta, va_gt, va_txt, clip_zero=False)
    print(f"[VAL V0 ] ACF={v0_va['ACF-MAE']:.4f} FID={v0_va['FID']:.3f} ExtW={v0_va['Ext-Hit']:.3f} SubW={v0_va['Sub-Comp']:.3f} dSev={v0_va['Delta-Sev']:+.3f} Seg={v0_va['Seg-Acc']:.3f} Amp={v0_va['Amp-MAE']:.4f} CTTP={v0_va['CTTP']:.2f} J={v0_va['J-FTSD']:.3f} ACCR={v0_va['ACCR-All']:.4f}", flush=True)

    locks = [(2, 1, "2_1"), (4, 1, "4_1"), (2, -1, "2_0")]
    records = []
    for tau in (0.25, 0.35):
        for t_ext, t_sub, lname in locks:
            for temp_k in (0.5, 1.0):
                cfg = {"tau_ext": tau, "t_ext": t_ext, "t_sub": t_sub, "sub_scale": 1.0 if t_sub >= 0 else 0.0, "lock": lname, "temp_k": temp_k, "gain_scale": 1.0, "clip_zero": False}
                arr = sample_fn("val", cfg)
                r = eval_fn(arr, va_ref, va_meta, va_gt, va_txt, clip_zero=False)
                sc = score_3axis(r, v0_va)
                records.append({"stage": "A", "cfg": cfg, "metrics": r, "score": sc})
                print(f"  [A tau={tau:.2f} {lname:3s} T={temp_k:.1f}] S3={sc['Score3']:+.4f} (A1={sc['Axis1']:+.3f} A2={sc['Axis2']:+.3f} A3={sc['Axis3']:+.3f} G={'Y' if sc['GuardOK'] else 'N'}) | ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} ExtW={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} ACCR={r['ACCR-All']:.4f}", flush=True)

    best_a = max(records, key=lambda x: x["score"]["Score3"])["cfg"]
    print(f"--> Stage A winner: {best_a}", flush=True)

    sub_vals = (0.0, 0.5, 1.0) if best_a["t_sub"] >= 0 else (0.0,)
    gain_vals = (0.75, 0.90, 1.00, 1.15, 1.30)
    seen = {(best_a["sub_scale"], best_a["gain_scale"])}
    for sub_s in sub_vals:
        for g_s in gain_vals:
            if (sub_s, g_s) in seen:
                continue
            cfg = {**best_a, "sub_scale": sub_s, "gain_scale": g_s}
            arr = sample_fn("val", cfg)
            r = eval_fn(arr, va_ref, va_meta, va_gt, va_txt, clip_zero=False)
            sc = score_3axis(r, v0_va)
            records.append({"stage": "B", "cfg": cfg, "metrics": r, "score": sc})
            print(f"  [B sub={sub_s:.1f} gain={g_s:.2f}] S3={sc['Score3']:+.4f} (A1={sc['Axis1']:+.3f} A2={sc['Axis2']:+.3f} A3={sc['Axis3']:+.3f} G={'Y' if sc['GuardOK'] else 'N'}) | ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} ExtW={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} ACCR={r['ACCR-All']:.4f}", flush=True)

    best_bal = max(records, key=lambda x: x["score"]["Score3"])
    guarded = [x for x in records if x["score"]["GuardOK"]]
    best_guard = max(guarded, key=lambda x: x["score"]["GuardScore"]) if guarded else best_bal

    if allow_clip_zero:
        for label, base_rec in [("bal", best_bal), ("guard", best_guard)]:
            cfg = {**base_rec["cfg"], "clip_zero": True}
            arr = sample_fn("val", cfg)
            r = eval_fn(arr, va_ref, va_meta, va_gt, va_txt, clip_zero=True)
            sc = score_3axis(r, v0_va)
            records.append({"stage": f"C_{label}", "cfg": cfg, "metrics": r, "score": sc})
            print(f"  [C clip0 {label:5s} sub={cfg['sub_scale']:.1f} gain={cfg['gain_scale']:.2f}] S3={sc['Score3']:+.4f} (A1={sc['Axis1']:+.3f} A2={sc['Axis2']:+.3f} A3={sc['Axis3']:+.3f} G={'Y' if sc['GuardOK'] else 'N'}) | ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} ExtW={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} ACCR={r['ACCR-All']:.4f}", flush=True)
        best_bal = max(records, key=lambda x: x["score"]["Score3"])
        guarded = [x for x in records if x["score"]["GuardOK"]]
        best_guard = max(guarded, key=lambda x: x["score"]["GuardScore"]) if guarded else best_bal

    v0_te = eval_fn(sample_v0_fn("test"), te_ref, te_meta, te_gt, te_txt, clip_zero=False)
    bal_te = eval_fn(sample_fn("test", best_bal["cfg"]), te_ref, te_meta, te_gt, te_txt, clip_zero=best_bal["cfg"]["clip_zero"])
    grd_te = eval_fn(sample_fn("test", best_guard["cfg"]), te_ref, te_meta, te_gt, te_txt, clip_zero=best_guard["cfg"]["clip_zero"])

    print(f"\n--- {name} TEST (1,000, seed=0) ---", flush=True)
    for tag, r in [("V0      ", v0_te), ("BAL_3AX ", bal_te), ("GUARDED ", grd_te)]:
        print(f"  [{tag}] ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} ExtW={r['Ext-Hit']:.3f} SubW={r['Sub-Comp']:.3f} dSev={r['Delta-Sev']:+.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    return {
        "val_v0": v0_va,
        "val_records": records,
        "winner_balanced_cfg": best_bal["cfg"],
        "winner_guarded_cfg": best_guard["cfg"],
        "test_v0": v0_te,
        "test_balanced": bal_te,
        "test_guarded": grd_te,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    all_out = {}

    # 1. Precipitation (16k)
    p_dir = ROOT / "data" / "trace-precip"
    p_info = json.loads((p_dir / "meta.json").read_text(encoding="utf-8"))
    mu_p, sd_p, thr_p = float(p_info["mu"]), float(p_info["sd"]), float(p_info["raw_threshold"])
    tr_x = np.load(p_dir / "train_ts.npy").astype(np.float32)
    va_x = np.load(p_dir / "val_ts.npy").astype(np.float32)
    te_x = np.load(p_dir / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(p_dir / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(p_dir / "val_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(p_dir / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_ev_regime_to_meta(dict(np.load(p_dir / "train_meta_gt.npz")))
    va_meta = dict(np.load(p_dir / "val_meta_gt.npz"))
    te_meta = dict(np.load(p_dir / "test_meta_gt.npz"))
    p_cache = p_dir / "qwen_cache_aug"
    qf_va, qm_va = encode_qwen(va_caps, p_cache / "val1500.pt", device, max_len=64)
    qf_te, qm_te = encode_qwen(te_caps, p_cache / "test1k.pt", device, max_len=64)

    ckpt_p = torch.load(ROOT / "outputs" / "trace_verbalts_host" / "best.pt", map_location=device, weights_only=False)
    vocab_p = ckpt_p["vocab"]
    h_p = SynthEXVerbalTS(ckpt_p["diff_cfg"], ckpt_p["cond_cfg"], vocab_size=len(vocab_p)).to(device)
    h_p.load_state_dict(ckpt_p["model"])
    h_p.eval()

    kn_p = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    bs_p = compute_bin_std(tr_meta["r_gt"], device)
    kt_p = kn_p["topo"] if "topo" in kn_p else np.ones(len(kn_p["kernels_real"]), dtype=np.int64)
    pl_p = KernelFixLSIHPlugin(
        kernels_real=kn_p["kernels_real"], kernels_imag=kn_p["kernels_imag"], kernel_pol=kn_p["polarity"],
        kernel_topo=kt_p, bin_std=bs_p, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    pl_p.load_state_dict(torch.load(ROOT / "outputs" / "real_kernel_fix_v1" / "precipitation_16k" / "lsih_kfix.pt", map_location=device, weights_only=False))
    pl_p.eval()

    tr_gt_p = extract_trace_targets(tr_meta)
    va_gt_p = extract_trace_targets(va_meta)
    te_gt_p = extract_trace_targets(te_meta)
    attr_p, ets_p, mj_p, cj_p, mt_p, ct_p, vtxt_p, ttxt_p = train_evaluators(
        tr_x[:, :, 0], tr_caps, va_caps, te_caps, tr_gt_p, device
    )

    def p_v0(split: str) -> np.ndarray:
        qf, qm, caps = (qf_va, qm_va, va_caps) if split == "val" else (qf_te, qm_te, te_caps)
        return _ddim_sample_v0(h_p, qf, qm, device, is_qwen_host=False, caps=caps, vocab=vocab_p, is_determin=True, seed=0)

    def p_samp(split: str, cfg: dict) -> np.ndarray:
        qf, qm, caps = (qf_va, qm_va, va_caps) if split == "val" else (qf_te, qm_te, te_caps)
        return _ddim_sample_with_plugin(
            h_p, pl_p, qf, qm, device, is_qwen_host=False, caps=caps, vocab=vocab_p,
            tau_ext=cfg["tau_ext"], t_ext=cfg["t_ext"], t_sub=cfg["t_sub"],
            sub_scale=cfg["sub_scale"], temp_k=cfg["temp_k"], gain_scale=cfg["gain_scale"],
            is_determin=True, seed=0, mainlobe=cfg.get("mainlobe", False),
        )

    all_out["precipitation_16k"] = _dispatch(
        "Precipitation (16k)", "precipitation_16k",
        make_eval_fn(attr_p, ets_p, mj_p, cj_p, mt_p, ct_p, mu_p, sd_p, thr_p, device),
        p_samp, p_v0,
        va_x[:, :, 0], va_meta, va_gt_p, vtxt_p,
        te_x[:, :, 0], te_meta, te_gt_p, ttxt_p,
        allow_clip_zero=True,
    )

    # 2. Traffic-18k
    t_dir = ROOT / "data" / "traffic-18k"
    t_info = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
    mu_t, sd_t, thr_t = float(t_info["mu"]), float(t_info["sd"]), float(t_info["raw_threshold"])
    t_tr_x = np.load(t_dir / "train_ts.npy").astype(np.float32)
    t_va_x = np.load(t_dir / "val_ts.npy").astype(np.float32)
    t_te_x = np.load(t_dir / "test_ts.npy").astype(np.float32)
    t_tr_caps = [str(c) for c in np.load(t_dir / "train_text_caps.npy", allow_pickle=True)]
    t_va_caps = [str(c) for c in np.load(t_dir / "val_text_caps.npy", allow_pickle=True)]
    t_te_caps = [str(c) for c in np.load(t_dir / "test_text_caps.npy", allow_pickle=True)]
    t_tr_meta = add_transport_regime(dict(np.load(t_dir / "train_meta_gt.npz")))
    t_va_meta = dict(np.load(t_dir / "val_meta_gt.npz"))
    t_te_meta = dict(np.load(t_dir / "test_meta_gt.npz"))
    t_cache = t_dir / "qwen_cache"
    t_qf_va, t_qm_va = encode_qwen(t_va_caps, t_cache / "val.pt", device, max_len=48)
    t_qf_te, t_qm_te = encode_qwen(t_te_caps, t_cache / "test.pt", device, max_len=48)

    ckpt_t = torch.load(ROOT / "outputs" / "traffic18k_verbalts_host" / "best.pt", map_location=device, weights_only=False)
    h_t = SynthEXVerbalTSQwen(ckpt_t["diff_cfg"], ckpt_t["cond_cfg"], qwen_dim=ckpt_t["qwen_dim"]).to(device)
    h_t.load_state_dict(ckpt_t["model"])
    h_t.eval()

    kn_t = np.load(ROOT / "outputs" / "traffic18k_kernels" / "unit_kernels_15x9.npz")
    bs_t = compute_bin_std(t_tr_meta["r_gt"], device)
    kt_t = kn_t["topo"] if "topo" in kn_t else np.ones(len(kn_t["kernels_real"]), dtype=np.int64)
    pl_t = KernelFixLSIHPlugin(
        kernels_real=kn_t["kernels_real"], kernels_imag=kn_t["kernels_imag"], kernel_pol=kn_t["polarity"],
        kernel_topo=kt_t, bin_std=bs_t, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    pl_t.load_state_dict(torch.load(ROOT / "outputs" / "traffic18k_kfix" / "lsih_kfix.pt", map_location=device, weights_only=False))
    pl_t.eval()

    t_tr_gt = extract_transport_targets(t_tr_meta)
    t_va_gt = extract_transport_targets(t_va_meta)
    t_te_gt = extract_transport_targets(t_te_meta)
    attr_t, ets_t, mj_t, cj_t, mt_t, ct_t, vtxt_t, ttxt_t = train_evaluators(
        t_tr_x[:, :, 0], t_tr_caps, t_va_caps, t_te_caps, t_tr_gt, device
    )

    def t_v0(split: str) -> np.ndarray:
        qf, qm = (t_qf_va, t_qm_va) if split == "val" else (t_qf_te, t_qm_te)
        return _ddim_sample_v0(h_t, qf, qm, device, is_qwen_host=True, caps=None, vocab=None, is_determin=False, seed=0)

    def t_samp(split: str, cfg: dict) -> np.ndarray:
        qf, qm = (t_qf_va, t_qm_va) if split == "val" else (t_qf_te, t_qm_te)
        return _ddim_sample_with_plugin(
            h_t, pl_t, qf, qm, device, is_qwen_host=True, caps=None, vocab=None,
            tau_ext=cfg["tau_ext"], t_ext=cfg["t_ext"], t_sub=cfg["t_sub"],
            sub_scale=cfg["sub_scale"], temp_k=cfg["temp_k"], gain_scale=cfg["gain_scale"],
            is_determin=False, seed=0, mainlobe=cfg.get("mainlobe", False),
        )

    all_out["traffic_18k"] = _dispatch(
        "Traffic-18k", "traffic_18k",
        make_eval_fn(attr_t, ets_t, mj_t, cj_t, mt_t, ct_t, mu_t, sd_t, thr_t, device),
        t_samp, t_v0,
        t_va_x[:, :, 0], t_va_meta, t_va_gt, vtxt_t,
        t_te_x[:, :, 0], t_te_meta, t_te_gt, ttxt_t,
        allow_clip_zero=False,
    )

    (OUT / ("results_mainlobe.json" if ML_ONLY else "results.json")).write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT}", flush=True)


ML_ONLY = "--mainlobe" in sys.argv


def _dispatch(name, key, *args, allow_clip_zero):
    if ML_ONLY:
        return run_mainlobe_only(name, key, *args, allow_clip_zero=allow_clip_zero)
    return run_dataset(name, *args, allow_clip_zero=allow_clip_zero)


if __name__ == "__main__":
    main()
