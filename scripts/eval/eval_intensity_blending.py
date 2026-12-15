"""Test the two high-priority ideas from 2026-12-15-intensity-blending.md
on all 3 datasets (VerbalTS Diffusion, strict same-seed seed=0):
  1) Transportation      (real morphological, 960/240)
  2) Precipitation (16k) (real w/ event cues, 16000/1000)
  3) Synth-EX (test_id)  (synthetic benchmark, 20000/1000)

Change 1 (Inference-only, zero retraining — Differential Diffusion + Limited Interval Guidance):
  - diff_lock_4_1   : ext frames (p_ext>=0.35) locked step<=4; sub frames locked step<=1; f<=1 always fresh
  - diff_lock_4_0s  : ext frames locked step<=4 (s=1.0); sub frames soft s=0.7 & unlocked; f<=1 always fresh

Change 2 (Kontinuous Kontext — Continuous Strength Head in LSIH):
  - Adds a tiny Linear(64, 1) -> sigmoid head predicting normalized event prominence s_hat in [0, 1]
    (supervised by meta_gt ev_prominence on active segments).
  - At inference, uses continuous s_hat to modulate both blending strength & effective lock window
    t_lock(s_hat) = round(4 * s_hat) per frame (band-decoupled on f>=2 only; f<=1 always fresh!).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "archive") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "archive"))
if str(ROOT / "scripts" / "train") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "train"))
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_handover_methods import sample_with_handover  # noqa: E402
from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats  # noqa: E402
from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME, istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, eval_physics  # noqa: E402
from run_transport_lsih_unified import add_transport_regime, eval_transport_physics  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin  # noqa: E402
from train_plugin import build_time_event_mask, cache_host_latents, compute_bin_std  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

OUT = ROOT / "outputs" / "intensity_blending_eval"


class KontinuousLSIHPlugin(LSIHExtremePlugin):
    """LSIHExtremePlugin + lightweight continuous strength regression head s_hat in [0, 1]."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.strength_head = nn.Linear(self.d_model, 1)

    def forward_with_strength(self, x0_hat, t, q_feats, q_mask):
        out = self.forward(x0_hat, t, q_feats, q_mask)
        # Compute continuous strength per segment directly from pure text (zero x0_hat leakage!)
        B = q_feats.shape[0]
        txt_h = self.txt_adapter(q_feats.float())
        txt_pad = ~q_mask
        q_pos = self.lsih.pos_q.expand(B, -1, -1)
        u, _ = self.lsih.pos_attn(q_pos, txt_h, txt_h, key_padding_mask=txt_pad, need_weights=False)
        u = self.lsih.pos_mlp(self.lsih.pos_norm(u + q_pos))
        s_hat = torch.sigmoid(self.strength_head(u).squeeze(-1))  # (B, 3) in (0, 1)
        out["s_hat"] = s_hat
        return out


def build_strength_targets(meta: dict, indices: np.ndarray, p_scale: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    B = len(indices)
    valid = meta["ev_valid"][indices]
    centers = meta["ev_center"][indices]
    if "ev_prominence" in meta:
        prom = meta["ev_prominence"][indices]
    elif "ev_amp" in meta:
        prom = meta["ev_amp"][indices]
    else:
        prom = np.abs(meta["raw_ts"][indices, np.clip(centers, 0, 127)])
    s_gt = torch.zeros(B, 3, device=device)
    a_gt = torch.zeros(B, 3, device=device)
    for b in range(B):
        for j in range(valid.shape[1]):
            if not valid[b, j]:
                continue
            s = min(2, int(int(centers[b, j]) * 3 / 128.0))
            a_gt[b, s] = 1.0
            s_gt[b, s] = float(np.clip(abs(float(prom[b, j])) / max(p_scale, 1e-4), 0.0, 1.0))
    return s_gt, a_gt


def train_kontinuous(plugin: KontinuousLSIHPlugin, x0_hats, t_cache, idx_cache, tr_x_flat, tr_meta, qf_tr, qm_tr, p_scale: float, device, epochs=20, label=""):
    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    for ep in range(1, epochs + 1):
        plugin.train()
        tot_l, s_l = [], []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin.forward_with_strength(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            s_gt, s_mask = build_strength_targets(tr_meta, idx_np, p_scale, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            l_str = (F.smooth_l1_loss(out["s_hat"], s_gt, reduction="none") * s_mask).sum() / s_mask.sum().clamp_min(1.0)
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
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int + 0.5 * l_str
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
            tot_l.append(float(loss.detach())); s_l.append(float(l_str.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"  [{label}] ep {ep:02d}/{epochs} loss={np.mean(tot_l):.4f} l_str={np.mean(s_l):.4f}", flush=True)


@torch.no_grad()
def sample_diff_lock(
    host,
    plugin: LSIHExtremePlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    t_ca: int,
    device: torch.device,
    mode: str = "diff_lock_4_1",
    host_is_qwen: bool = False,
    caps: list[str] | None = None,
    vocab: dict[str, int] | None = None,
    seed: int = 0,
    is_determin: bool = False,
) -> np.ndarray:
    """Band-decoupled Differential Diffusion sampling (f<=1 always fresh S_bg!)."""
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
    for i in range(0, len(qf_all), 128):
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

                if mode == "kontinuous":
                    out = plugin.forward_with_strength(x0_hat, t, qf, qm)
                    ip = out["intent_pred"]
                    smasks = ip["seg_frame_masks"]  # (3, 33)
                    s_hat = out["s_hat"]            # (B, 3) in (0, 1)
                    act_p = ip["active_prob"]       # (B, 3)
                    # Continuous frame strength field s_field (B, 33)
                    s_field = torch.einsum("bs,sf->bf", act_p * s_hat, smasks).clamp(0.0, 1.0)
                    # Continuous per-frame lock window in [0, 4]
                    lock_thr = torch.round(4.0 * s_field).unsqueeze(1)  # (B, 1, 33)
                    lock_mask = (float(step) <= lock_thr).float()
                    # Blend strength field: full inside active ext, proportional for sub
                    M_spec = (ip["frame_mask"] * ip["g_txt_prob"].view(B, 1) * (0.45 + 0.55 * s_field)).clamp(0.0, 1.0).unsqueeze(1)
                else:
                    out = plugin(x0_hat, t, qf, qm)
                    ip = out["intent_pred"]
                    smasks = ip["seg_frame_masks"]  # (3, 33)
                    rp = ip["regime_probs"]         # (B, 3, 3)
                    is_ext_seg = (rp[:, :, 2] >= 0.35).float() * ip["active_prob"]
                    is_sub_seg = ((rp[:, :, 1] >= 0.35) & (rp[:, :, 2] < 0.35)).float() * ip["active_prob"]
                    ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                    sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                    g_b = ip["g_txt_prob"].view(B, 1)
                    if mode == "diff_lock_4_1":
                        lock_mask = torch.maximum(
                            (ext_f >= 0.3).float() * float(step <= 4),
                            (sub_f >= 0.3).float() * float(step <= 1),
                        ).unsqueeze(1)
                        M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)
                    elif mode == "diff_lock_4_0s":
                        lock_mask = ((ext_f >= 0.3).float() * float(step <= 4)).unsqueeze(1)
                        soft_m = torch.maximum(ext_f, 0.7 * sub_f)
                        M_spec = (soft_m * g_b).clamp(0.0, 1.0).unsqueeze(1)
                    else:
                        raise ValueError(mode)

                S_bg = stft_1d(x0_bg, win)
                E_cur = out["Y_ev"]
                if E_prev is None:
                    E_ev = E_cur
                else:
                    E_ev = lock_mask * E_prev + (1.0 - lock_mask) * E_cur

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
                x = ddim.reverse(x, eff_noise, t, noise, is_determin=is_determin)
            else:
                x = ddim.reverse(x, pred_noise, t, noise, is_determin=is_determin)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def run_transport(device: torch.device) -> dict:
    print("\n================ 1. TRANSPORTATION (seed=0) ================", flush=True)
    DATA = ROOT / "data" / "e4gen-transport"
    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])
    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta_raw = dict(np.load(DATA / "train_meta_gt.npz"))
    te_meta_raw = dict(np.load(DATA / "test_meta_gt.npz"))
    tr_meta = add_transport_regime(tr_meta_raw)
    q_tr = torch.load(DATA / "qwen_cache" / "train.pt", map_location="cpu", weights_only=False)
    q_te = torch.load(DATA / "qwen_cache" / "test.pt", map_location="cpu", weights_only=False)

    ckpt = torch.load(ROOT / "outputs" / "transport_verbalts_host" / "best.pt", map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    tr_ids, tr_mask, _ = tokenize_text(tr_caps, vocab=vocab)
    te_ids, te_mask, _ = tokenize_text(te_caps, vocab=vocab)

    knpz = np.load(ROOT / "outputs" / "transport_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plug_base = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug_base.load_state_dict(torch.load(ROOT / "outputs" / "transport_lsih_unified" / "lsih_unified.pt", map_location=device, weights_only=False))

    # Train KontinuousLSIH
    prom_key = "ev_prominence" if "ev_prominence" in tr_meta else "ev_amp"
    p_scale = float(np.percentile(np.abs(tr_meta[prom_key][tr_meta["ev_valid"] > 0]), 95))
    torch.manual_seed(0)
    plug_k = KontinuousLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    x0_hats, t_cache, idx_cache = cache_host_latents(host, np.transpose(tr_x, (0, 2, 1)), tr_ids, tr_mask, 20, 4, device)
    train_kontinuous(plug_k, x0_hats, t_cache, idx_cache, tr_x[:, :, 0], tr_meta, q_tr["feats"], q_tr["masks"], p_scale, device, epochs=20, label="Trans-Kontinuous")

    # Evaluators
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(30):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=128, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()
    tr_gt, te_gt = extract_transport_targets(tr_meta_raw), extract_transport_targets(te_meta_raw)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(40):
        attr.train()
        for xb, tb, rb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=128, shuffle=True):
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    @torch.no_grad()
    def _eval(lbl, arr):
        ets = lambda a: np.concatenate([cttp.get_ts_embedding(torch.from_numpy(a[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(a), 256)], axis=0)
        etxt = lambda ids, m: np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(m[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)
        gts, ttxt = ets(arr), etxt(te_c_ids, te_c_m)
        rts, rtxt = ets(tr_x[:, :, 0]), etxt(c_ids, c_m)
        cttp_s = float(np.mean(np.sum(gts * ttxt, axis=-1)) * 100.0)
        jftsd_s = frechet_distance(*stats(np.concatenate([rts, rtxt], axis=1)), *stats(np.concatenate([gts, ttxt], axis=1)))
        ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
        pt, pr = ao["seg_topo_logits"].argmax(-1).cpu().numpy(), ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        gt_reg = te_gt["seg_reg"]
        accr = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == gt_reg).mean()))
        ext_h, sub_c, ftr = float((pr[gt_reg == 2] == 2).mean()), float((pr[gt_reg == 1] == 1).mean()), float((pr[gt_reg == 0] > 0).mean())
        phys = eval_transport_physics(arr, te_x, te_meta_raw["raw_ts"], te_meta_raw, mu, sd)
        d = {"CTTP": cttp_s, "J-FTSD": jftsd_s, "ACCR-All": accr, "Ext-Hit": ext_h, "Sub-Comp": sub_c, "FTR": ftr, **phys}
        print(f"  [{lbl:16s}] CTTP={cttp_s:.2f} J-FTSD={jftsd_s:.3f} ACCR={accr:.4f} Ext={ext_h:.4f} Sub={sub_c:.4f} FTR={ftr:.4f} Seg={phys['Seg-Acc']:.4f} Amp={phys['Peak-Amp-MAE']:.4f} POT={phys['POT-Tail-W1']:.4f} ACF={phys['ACF-MAE']:.4f}", flush=True)
        return d

    torch.manual_seed(0)
    tp_s = torch.arange(128, dtype=torch.float32, device=device)
    vs = [host.sample_ddim((len(te_caps[i:i+128]), 1, 128), tp_s.unsqueeze(0).expand(len(te_caps[i:i+128]), -1), torch.from_numpy(te_ids[i:i+128]).to(device), torch.from_numpy(te_mask[i:i+128]).to(device))[:, 0, :].cpu().numpy() for i in range(0, len(te_caps), 128)]
    res = {"V0": _eval("V0", np.concatenate(vs, axis=0))}
    for lbl, fn in [
        ("spec_tlock4", lambda: sample_with_handover(host, plug_base, q_te["feats"], q_te["masks"], 20, device, handover="spec_tlock4", host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0)),
        ("diff_lock_4_1", lambda: sample_diff_lock(host, plug_base, q_te["feats"], q_te["masks"], 20, device, mode="diff_lock_4_1", host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0)),
        ("diff_lock_4_0s", lambda: sample_diff_lock(host, plug_base, q_te["feats"], q_te["masks"], 20, device, mode="diff_lock_4_0s", host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0)),
        ("kontinuous", lambda: sample_diff_lock(host, plug_k, q_te["feats"], q_te["masks"], 20, device, mode="kontinuous", host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0)),
    ]:
        res[lbl] = _eval(lbl, fn())
    return res


def run_precip(device: torch.device) -> dict:
    print("\n================ 2. PRECIPITATION 16k (seed=0) ================", flush=True)
    DATA = ROOT / "data" / "trace-precip"
    CACHE = DATA / "qwen_cache_aug"
    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])
    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta_raw = dict(np.load(DATA / "train_meta_gt.npz"))
    te_meta_raw = dict(np.load(DATA / "test_meta_gt.npz"))
    tr_meta = add_ev_regime_to_meta(tr_meta_raw)
    q_tr = torch.load(CACHE / "train16k.pt", map_location="cpu", weights_only=False)
    q_te = torch.load(CACHE / "test1k.pt", map_location="cpu", weights_only=False)

    ckpt = torch.load(ROOT / "outputs" / "trace_verbalts_host" / "best.pt", map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    tr_ids, tr_mask, _ = tokenize_text(tr_caps, vocab=vocab)
    te_ids, te_mask, _ = tokenize_text(te_caps, vocab=vocab)

    knpz = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plug_base = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug_base.load_state_dict(torch.load(ROOT / "outputs" / "precip_aug_lsih_unified" / "lsih_seg3_aug.pt", map_location=device, weights_only=False))

    prom_key = "ev_prominence" if "ev_prominence" in tr_meta else "ev_amp"
    p_scale = float(np.percentile(np.abs(tr_meta[prom_key][tr_meta["ev_valid"] > 0]), 95))
    torch.manual_seed(0)
    plug_k = KontinuousLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    x0_hats, t_cache, idx_cache = cache_host_latents(host, np.transpose(tr_x, (0, 2, 1)), tr_ids, tr_mask, 20, 1, device)
    train_kontinuous(plug_k, x0_hats, t_cache, idx_cache, tr_x[:, :, 0], tr_meta, q_tr["feats"], q_tr["masks"], p_scale, device, epochs=20, label="Precip-Kontinuous")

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
    tr_gt, te_gt = extract_trace_targets(tr_meta_raw), extract_trace_targets(te_meta_raw)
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
    def _eval(lbl, arr):
        ets = lambda a: np.concatenate([cttp.get_ts_embedding(torch.from_numpy(a[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(a), 256)], axis=0)
        etxt = lambda ids, m: np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(m[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)
        gts, ttxt = ets(arr), etxt(te_c_ids, te_c_m)
        rts, rtxt = ets(tr_x[:, :, 0]), etxt(c_ids, c_m)
        cttp_s = float(np.mean(np.sum(gts * ttxt, axis=-1)) * 100.0)
        jftsd_s = frechet_distance(*stats(np.concatenate([rts, rtxt], axis=1)), *stats(np.concatenate([gts, ttxt], axis=1)))
        ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
        pt, pr = ao["seg_topo_logits"].argmax(-1).cpu().numpy(), ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        gt_reg = te_gt["seg_reg"]
        accr = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == gt_reg).mean()))
        ext_h, sub_c, ftr = float((pr[gt_reg == 2] == 2).mean()), float((pr[gt_reg == 1] == 1).mean()), float((pr[gt_reg == 0] > 0).mean())
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x))))
        phys = eval_physics(arr, te_meta_raw["raw_ts"], te_meta_raw, mu, sd)
        d = {"CTTP": cttp_s, "J-FTSD": jftsd_s, "ACCR-All": accr, "Ext-Hit": ext_h, "Sub-Comp": sub_c, "FTR": ftr, "ACF-MAE": acf_m, **phys}
        print(f"  [{lbl:16s}] CTTP={cttp_s:.2f} J-FTSD={jftsd_s:.3f} ACCR={accr:.4f} Ext={ext_h:.4f} Sub={sub_c:.4f} FTR={ftr:.4f} Seg={phys['Seg-Acc']:.4f} Amp={phys['Peak-Amp-MAE']:.2f} POT={phys['POT-Tail-W1']:.3f} ACF={acf_m:.4f}", flush=True)
        return d

    torch.manual_seed(0)
    tp_s = torch.arange(128, dtype=torch.float32, device=device)
    vs = [host.sample_ddim((len(te_caps[i:i+128]), 1, 128), tp_s.unsqueeze(0).expand(len(te_caps[i:i+128]), -1), torch.from_numpy(te_ids[i:i+128]).to(device), torch.from_numpy(te_mask[i:i+128]).to(device))[:, 0, :].cpu().numpy() for i in range(0, len(te_caps), 128)]
    res = {"V0": _eval("V0", np.concatenate(vs, axis=0))}
    for lbl, fn in [
        ("spec_tlock4", lambda: sample_with_handover(host, plug_base, q_te["feats"], q_te["masks"], 20, device, handover="spec_tlock4", host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0)),
        ("diff_lock_4_1", lambda: sample_diff_lock(host, plug_base, q_te["feats"], q_te["masks"], 20, device, mode="diff_lock_4_1", host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0)),
        ("diff_lock_4_0s", lambda: sample_diff_lock(host, plug_base, q_te["feats"], q_te["masks"], 20, device, mode="diff_lock_4_0s", host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0)),
        ("kontinuous", lambda: sample_diff_lock(host, plug_k, q_te["feats"], q_te["masks"], 20, device, mode="kontinuous", host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0)),
    ]:
        res[lbl] = _eval(lbl, fn())
    return res


def run_synthex(device: torch.device) -> dict:
    print("\n================ 3. SYNTH-EX test_id (seed=0) ================", flush=True)
    DATA = ROOT / "data" / "synth-ex"
    ckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    te_x = np.load(DATA / "test_id_ts.npy")[:, :, 0].astype(np.float32)
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    te_caps = [str(c) for c in np.load(DATA / "test_id_text_caps.npy", allow_pickle=True)]
    te_meta = dict(np.load(DATA / "test_id_meta_gt.npz"))
    q_tr = torch.load(DATA / "qwen_cache" / "train.pt", map_location="cpu", weights_only=False)
    q_te = torch.load(DATA / "qwen_cache" / "test_id.pt", map_location="cpu", weights_only=False)

    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plug_base = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug_base.load_state_dict(torch.load(ROOT / "outputs" / "lsih_gain_sharpening" / "synthex" / "lsih_seg3.pt", map_location=device, weights_only=False))

    prom_key = "ev_prominence" if "ev_prominence" in tr_meta else "ev_amp"
    p_scale = float(np.percentile(np.abs(tr_meta[prom_key][tr_meta["ev_valid"] > 0]), 95))
    torch.manual_seed(0)
    plug_k = KontinuousLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), q_tr["feats"], q_tr["masks"], 20, 1, device)
    train_kontinuous(plug_k, x0_hats, t_cache, idx_cache, tr_x[:, :, 0], tr_meta, q_tr["feats"], q_tr["masks"], p_scale, device, epochs=20, label="SynthEX-Kontinuous")

    res = {}
    for lbl, fn in [
        ("V0", lambda: np.concatenate([host.sample_ddim((len(q_te["feats"][i:i+128]), 1, 128), torch.arange(128, dtype=torch.float32, device=device).unsqueeze(0).expand(len(q_te["feats"][i:i+128]), -1), q_te["feats"][i:i+128].to(device), q_te["masks"][i:i+128].to(device))[:, 0, :].cpu().numpy() for i in range(0, len(q_te["feats"]), 128)], axis=0)),
        ("spec_tlock4", lambda: sample_with_handover(host, plug_base, q_te["feats"], q_te["masks"], 20, device, handover="spec_tlock4", host_is_qwen=True, seed=0)),
        ("diff_lock_4_1", lambda: sample_diff_lock(host, plug_base, q_te["feats"], q_te["masks"], 20, device, mode="diff_lock_4_1", host_is_qwen=True, seed=0)),
        ("diff_lock_4_0s", lambda: sample_diff_lock(host, plug_base, q_te["feats"], q_te["masks"], 20, device, mode="diff_lock_4_0s", host_is_qwen=True, seed=0)),
        ("kontinuous", lambda: sample_diff_lock(host, plug_k, q_te["feats"], q_te["masks"], 20, device, mode="kontinuous", host_is_qwen=True, seed=0)),
    ]:
        if lbl == "V0":
            torch.manual_seed(0)
        arr = fn()
        dist = eval_cttp_and_jftsd(arr, te_caps, device)
        accr = eval_accr(arr, te_meta, device)
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x))))
        res[lbl] = {**dist, **accr, "ACF-MAE": acf_m}
        print(f"  [{lbl:16s}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} FID={dist['FID']:.3f} ACCR={accr['ACCR-All']:.4f} Ext={accr['Extreme-Hit']:.4f} Sub={accr['Sub-Compliance']:.4f} FTR={accr['False-Trigger-Rate']:.4f} ACF={acf_m:.4f}", flush=True)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {
        "transportation": run_transport(device),
        "precipitation": run_precip(device),
        "synthex": run_synthex(device),
    }
    (OUT / "all_results_seed0.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT / 'all_results_seed0.json'}", flush=True)


if __name__ == "__main__":
    main()
