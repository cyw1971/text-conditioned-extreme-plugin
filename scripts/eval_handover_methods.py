"""Inference-only benchmark of band-decoupled & asymmetric peak-preserving handover modes
across ALL THREE datasets using already-saved unified single-stage LSIH-Seg3 (+ thresh_0.35) checkpoints:
  1) Transportation (outputs/transport_lsih_unified/lsih_unified.pt)
  2) Precip-Pure    (outputs/lsih_gain_sharpening/precip_pure/lsih_seg3.pt)
  3) Synth-EX       (outputs/lsih_gain_sharpening/synthex/lsih_seg3.pt)

Handover modes tested on exact same weights:
  - smooth_out       : baseline time-domain smooth_out (lam = 1 - alpha_bar)
  - t_lock4          : baseline time-domain hard lock (step <= 4)
  - spec_tlock4      : Plan 1 (band-decoupled: fresh f<=1, hard lock f>=2 for step <= 4)
  - spec_smooth_sqrt : Plan 1+2 (band-decoupled f>=2, lam = sqrt(1 - alpha_bar))
  - spec_asym        : Plan 3 (band-decoupled f>=2 + one-sided pushback guard, lam = 1 - alpha_bar)
  - spec_asym_sqrt   : Plan 3+2 (band-decoupled f>=2 + one-sided pushback guard, lam = sqrt(1 - alpha_bar))
"""

from __future__ import annotations

import json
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

from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats  # noqa: E402
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from run_pure_nonmorph_precip import eval_physics, strip_appended_cues  # noqa: E402
from run_transport_lsih_unified import eval_transport_physics  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin  # noqa: E402
from train_plugin import compute_bin_std  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS, build_configs  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

OUT = ROOT / "outputs" / "handover_comparison"
MODES = ["smooth_out", "t_lock4", "spec_tlock4", "spec_smooth_sqrt", "spec_asym", "spec_asym_sqrt"]


@torch.no_grad()
def sample_with_handover(
    host,
    plugin: LSIHExtremePlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    t_ca: int,
    device: torch.device,
    handover: str = "spec_asym",
    host_is_qwen: bool = True,
    caps: list[str] | None = None,
    vocab: dict[str, int] | None = None,
    seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = 0.35
    plugin.tau_sub = 0.35
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)

    if not host_is_qwen:
        ids_all, mask_all, _ = tokenize_text(caps, vocab=vocab)

    gens = []
    N = len(qf_all)
    for i in range(0, N, 128):
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = qf.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        if host_is_qwen:
            tokens, pad = host.attr_en(qf, qm)
        else:
            ib = torch.from_numpy(ids_all[i : i + 128]).to(device)
            mb = torch.from_numpy(mask_all[i : i + 128]).to(device)
            tokens, pad = host.attr_en(ib, mb)

        x = torch.randn((B, 1, 128), device=device)
        x_bg = None
        x0_prev = None
        E_prev = None  # (B, 15, 33) complex high-freq event band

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
                x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=True)

                if handover in ("smooth_out", "t_lock4"):
                    # Original time-domain modes
                    txt_h = plugin.txt_adapter(qf.float())
                    ip_pre = plugin.lsih(txt_h, ~qm)
                    m_time = (ip_pre["frame_mask"].repeat_interleave(4, dim=1)[:, :128] * ip_pre["g_txt_prob"].view(B, 1)).clamp(0.0, 1.0)
                    if handover == "t_lock4" and step <= 4 and x0_prev is not None:
                        x0_hat = (1.0 - m_time) * x0_bg + m_time * x0_prev
                    out = plugin(x0_hat, t, qf, qm)
                    x0_plugin = out["x0_tilde"]
                    if handover == "smooth_out" and x0_prev is not None:
                        lam_t = (ddim.one_minus_alpha_bar_sqrt[t] ** 2).view(B, 1)
                        x0_ev = lam_t * x0_plugin + (1.0 - lam_t) * x0_prev
                    else:
                        x0_ev = x0_plugin
                    x0_tilde = m_time * x0_ev + (1.0 - m_time) * x0_bg
                    x0_prev = x0_tilde
                else:
                    # Band-decoupled STFT handover: f<=1 ALWAYS fresh S_bg!
                    out = plugin(x0_hat, t, qf, qm)
                    ip = out["intent_pred"]
                    M_spec = (ip["frame_mask"] * ip["g_txt_prob"].view(B, 1)).clamp(0.0, 1.0).unsqueeze(1)  # (B, 1, 33)
                    S_bg = stft_1d(x0_bg, win)      # (B, 17, 33)
                    E_cur = out["Y_ev"]             # (B, 15, 33) complex

                    if E_prev is None:
                        E_ev = E_cur
                    elif handover == "spec_tlock4":
                        E_ev = E_prev if step <= 4 else E_cur
                    elif handover == "spec_smooth_sqrt":
                        lam = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1)
                        E_ev = lam * E_cur + (1.0 - lam) * E_prev
                    elif handover in ("spec_asym", "spec_asym_sqrt"):
                        lam = (
                            ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1)
                            if handover == "spec_asym_sqrt"
                            else (ddim.one_minus_alpha_bar_sqrt[t] ** 2).view(B, 1, 1)
                        )
                        # Frame-level energy comparison preserves cross-frequency phase coherence of kernels
                        e_cur = (E_cur.abs() ** 2).sum(dim=1, keepdim=True)
                        e_prev = (E_prev.abs() ** 2).sum(dim=1, keepdim=True)
                        pushback = (e_cur < e_prev).to(E_cur.real.dtype)
                        E_blend = lam * E_cur + (1.0 - lam) * E_prev
                        E_ev = pushback * E_blend + (1.0 - pushback) * E_cur
                    else:
                        raise ValueError(handover)

                    Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                    Y_full = torch.complex(
                        torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                        zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                    )
                    x0_tilde = istft_1d(Y_full, win)
                    E_prev = Y_ev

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


def eval_transportation(device: torch.device) -> dict:
    print("\n================ 1. TRANSPORTATION ================", flush=True)
    DATA = ROOT / "data" / "e4gen-transport"
    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])
    tr_x = np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    te_meta = dict(np.load(DATA / "test_meta_gt.npz"))
    q_te = torch.load(DATA / "qwen_cache" / "test.pt", map_location="cpu", weights_only=False)

    ckpt = torch.load(ROOT / "outputs" / "transport_verbalts_host" / "best.pt", map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    host.eval()

    knpz = np.load(ROOT / "outputs" / "transport_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(ROOT / "outputs" / "transport_lsih_unified" / "lsih_unified.pt", map_location=device, weights_only=False))

    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(30):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=128, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt, te_gt = extract_transport_targets(tr_meta), extract_transport_targets(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(40):
        attr.train()
        for xb, tb, rb in DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=128, shuffle=True):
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
    te_txt = _etxt(te_c_ids, te_c_m)

    def _eval(lbl, arr):
        gts = _ets(arr)
        cttp_s = float(np.mean(np.sum(gts * te_txt, axis=-1)) * 100.0)
        jftsd_s = frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, te_txt], axis=1)))
        with torch.no_grad():
            ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        gt_reg = te_gt["seg_reg"]
        accr = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == gt_reg).mean()))
        ext_h = float((pr[gt_reg == 2] == 2).mean())
        sub_c = float((pr[gt_reg == 1] == 1).mean())
        ftr = float((pr[gt_reg == 0] > 0).mean())
        phys = eval_transport_physics(arr, te_x, te_meta["raw_ts"], te_meta, mu, sd)
        d = {"CTTP": cttp_s, "J-FTSD": jftsd_s, "ACCR-All": accr, "Ext-Hit": ext_h, "Sub-Comp": sub_c, "FTR": ftr, **phys}
        print(f"  [{lbl:16s}] CTTP={cttp_s:.2f} J-FTSD={jftsd_s:.3f} ACCR={accr:.4f} Ext-Hit={ext_h:.4f} Sub-Comp={sub_c:.4f} FTR={ftr:.4f} Seg={phys['Seg-Acc']:.4f} Amp={phys['Peak-Amp-MAE']:.4f} POT={phys['POT-Tail-W1']:.4f} ACF={phys['ACF-MAE']:.4f}", flush=True)
        return d

    gen_v0 = np.load(ROOT / "outputs" / "transport_verbalts_host" / "gen_test.npy")
    if gen_v0.ndim == 3:
        gen_v0 = gen_v0[:, :, 0]
    res = {"V0": _eval("V0", gen_v0)}
    for m in MODES:
        gen = sample_with_handover(host, plugin, q_te["feats"], q_te["masks"], 20, device, handover=m, host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0)
        res[m] = _eval(m, gen)
    return res


def eval_precip_pure(device: torch.device, device_str: str) -> dict:
    print("\n================ 2. PRECIP-PURE ================", flush=True)
    DATA = ROOT / "data" / "trace-precip"
    CACHE = DATA / "qwen_cache_pure"
    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])
    tr_caps = strip_appended_cues([str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)[:6000]])
    te_caps = strip_appended_cues([str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)])
    tr_x = np.load(DATA / "train_ts.npy")[:6000, :, 0].astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_meta = {k: v[:6000] for k, v in np.load(DATA / "train_meta_gt.npz").items()}
    te_meta = dict(np.load(DATA / "test_meta_gt.npz"))
    q_te = torch.load(CACHE / "test1k.pt", map_location="cpu", weights_only=False)

    diff_cfg, cond_cfg = build_configs(device_str)
    host = SynthEXVerbalTSQwen(diff_cfg, cond_cfg, qwen_dim=1024)
    host.load_state_dict(torch.load(ROOT / "outputs" / "lsih_gain_sharpening" / "precip_pure" / "host.pt", map_location=device, weights_only=False))
    host.eval()

    knpz = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(ROOT / "outputs" / "lsih_gain_sharpening" / "precip_pure" / "lsih_seg3.pt", map_location=device, weights_only=False))

    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(18):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=256, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt, te_gt = extract_trace_targets(tr_meta), extract_trace_targets(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(20):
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
    te_txt = _etxt(te_c_ids, te_c_m)

    def _eval(lbl, arr):
        gts = _ets(arr)
        cttp_s = float(np.mean(np.sum(gts * te_txt, axis=-1)) * 100.0)
        jftsd_s = frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, te_txt], axis=1)))
        with torch.no_grad():
            ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        gt_reg = te_gt["seg_reg"]
        accr = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == gt_reg).mean()))
        ext_h = float((pr[gt_reg == 2] == 2).mean())
        sub_c = float((pr[gt_reg == 1] == 1).mean())
        ftr = float((pr[gt_reg == 0] > 0).mean())
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x))))
        phys = eval_physics(arr, te_meta["raw_ts"], te_meta, mu, sd)
        d = {"CTTP": cttp_s, "J-FTSD": jftsd_s, "ACCR-All": accr, "Ext-Hit": ext_h, "Sub-Comp": sub_c, "FTR": ftr, "ACF-MAE": acf_m, **phys}
        print(f"  [{lbl:16s}] CTTP={cttp_s:.2f} J-FTSD={jftsd_s:.3f} ACCR={accr:.4f} Ext-Hit={ext_h:.4f} Sub-Comp={sub_c:.4f} FTR={ftr:.4f} Seg={phys['Seg-Acc']:.4f} Amp={phys['Peak-Amp-MAE']:.2f} POT={phys['POT-Tail-W1']:.3f} ACF={acf_m:.4f}", flush=True)
        return d

    # Sample V0 fresh with seed 0
    torch.manual_seed(0)
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    v0_list = []
    with torch.no_grad():
        for i in range(0, len(q_te["feats"]), 128):
            fb, mb = q_te["feats"][i : i + 128].to(device), q_te["masks"][i : i + 128].to(device)
            v0_list.append(host.sample_ddim((fb.shape[0], 1, 128), tp_single.unsqueeze(0).expand(fb.shape[0], -1), fb, mb)[:, 0, :].cpu().numpy())
    res = {"V0": _eval("V0", np.concatenate(v0_list, axis=0))}
    for m in MODES:
        gen = sample_with_handover(host, plugin, q_te["feats"], q_te["masks"], 20, device, handover=m, host_is_qwen=True, seed=0)
        res[m] = _eval(m, gen)
    return res


def eval_synthex(device: torch.device) -> dict:
    print("\n================ 3. SYNTH-EX (test_id) ================", flush=True)
    DATA = ROOT / "data" / "synth-ex"
    ckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    host.eval()

    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    te_caps = [str(c) for c in np.load(DATA / "test_id_text_caps.npy", allow_pickle=True)]
    te_meta = dict(np.load(DATA / "test_id_meta_gt.npz"))
    te_x = np.load(DATA / "test_id_ts.npy")[:, :, 0].astype(np.float32)
    q_te = torch.load(DATA / "qwen_cache" / "test_id.pt", map_location="cpu", weights_only=False)
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(ROOT / "outputs" / "lsih_gain_sharpening" / "synthex" / "lsih_seg3.pt", map_location=device, weights_only=False))

    res = {}
    for m in MODES:
        gen = sample_with_handover(host, plugin, q_te["feats"], q_te["masks"], 20, device, handover=m, host_is_qwen=True, seed=0)
        dist = eval_cttp_and_jftsd(gen, te_caps, device)
        accr = eval_accr(gen, te_meta, device)
        acf_m = float(np.mean(np.abs(acf_vec(gen) - acf_vec(te_x))))
        res[m] = {**dist, **accr, "ACF-MAE": acf_m}
        print(f"  [{m:16s}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} FID={dist['FID']:.3f} ACCR={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f} FTR={accr['False-Trigger-Rate']:.4f} ACF={acf_m:.4f}", flush=True)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    all_res = {
        "transportation": eval_transportation(device),
        "precip_pure": eval_precip_pure(device, device_str),
        "synthex": eval_synthex(device),
    }
    (OUT / "all_handover_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved all handover results to {OUT / 'all_handover_results.json'}", flush=True)


if __name__ == "__main__":
    main()
