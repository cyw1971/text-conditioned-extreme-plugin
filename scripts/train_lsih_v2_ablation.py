"""LSIH v2 controlled ablation targeting the root causes diagnosed by diagnose_lsih_errors.py:

Root causes found:
  1) Precip-Pure class imbalance [73.3%, 21.4%, 5.3%] -> 51.5% of sub & 48.2% of ext collapsed to 'none',
     and active_prob median on GT=1 was only 0.566 (diluting every real spike).
  2) Synth-EX ext recall was only 0.649 (88/308 ext misclassified as sub).
  3) LSIHExtremePlugin did NOT have PosRefine (+16 params) yet.
  4) No boundary penalty preventing sub samples from overshooting past THETA_EXT.

Fixes tested in LSIH v2:
  - Stage 1: Standalone LSIH pretraining (20 ep) with class-weighted CE + active pos_weight + Focal gamma=1.5
  - Stage 2: Joint plugin training (20 ep) with 0.15x LR on LSIH, PosRefine (+16 params) + l_pos,
             and sub-overshoot boundary penalty l_sub_bnd
  - Inference: compare 'soft' vs 'thresh_0.35' (and active_prob check)

Runs primarily on PURE non-morphological Precipitation (reuses saved host.pt)
and also verifies on Synth-EX (reuses saved verbalts_qwen_host/best.pt).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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
from eval_transport_cttp_accr import TransportAttrEvaluator, frechet_distance, stats  # noqa: E402
from plugin.lsih import LearnableSemanticIntentHead, build_lsih_targets  # noqa: E402
from plugin.stft_utils import N_FFT, N_FRAME, N_FREQ, istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, eval_physics, strip_appended_cues  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from synthex.generator import THETA_EXT, THETA_VIS  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin, paraphrase_caps  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_verbalts_host import build_configs  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

CKPT_ROOT = ROOT / "outputs" / "lsih_gain_sharpening"
OUT = ROOT / "outputs" / "lsih_v2_ablation"


class LSIHExtremePluginV2(LSIHExtremePlugin):
    """LSIHExtremePlugin + optional PosRefine (+16 params zero-init spectral prior)."""

    def __init__(self, *args, use_pos_refine: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_pos_refine = bool(use_pos_refine)
        if self.use_pos_refine:
            self.pos_prior_head = nn.Conv1d(3, 1, kernel_size=5, padding=2)
            nn.init.zeros_(self.pos_prior_head.weight)
            nn.init.zeros_(self.pos_prior_head.bias)

    def forward(self, x0_hat: torch.Tensor, t: torch.Tensor, q_feats: torch.Tensor, q_mask: torch.Tensor):
        B = x0_hat.shape[0]
        device = x0_hat.device
        win = make_hann(device, x0_hat.dtype)
        S = stft_1d(x0_hat, win)
        S_ev = S[:, 2:, :]

        txt_h = self.txt_adapter(q_feats.float())
        txt_pad = ~q_mask
        intent_pred = self.lsih(txt_h, txt_pad)

        lf = torch.stack([S[:, 0, :].real, S[:, 1, :].real, S[:, 1, :].imag], dim=1).unsqueeze(2).expand(-1, -1, self.n_freq_ev, -1) / 3.0
        sr = (S_ev.real / self.bin_std).unsqueeze(1)
        si = (S_ev.imag / self.bin_std).unsqueeze(1)
        m_seg = intent_pred["frame_mask"].view(B, 1, 1, N_FRAME).expand(-1, 1, self.n_freq_ev, -1)
        inp = torch.cat([sr, si, lf, m_seg, self.coords.expand(B, -1, -1, -1)], dim=1)

        t_vec = self.step_emb(t.clamp(0, 49))
        feat = self.in_conv(inp)
        feat = self.attn1(self.block1(feat, t_vec), txt_h, txt_pad)
        feat = self.attn2(self.block2(feat, t_vec), txt_h, txt_pad)
        feat = self.block3(feat, t_vec)

        rho = torch.sigmoid(self.erasure_head(feat)).squeeze(1)
        f_frm = feat.mean(dim=2)
        addr_scores = self.addr_conv(f_frm).squeeze(1)
        if self.use_pos_refine:
            ev_e = (S_ev.abs() / self.bin_std).mean(dim=1)
            lf_mag = S[:, 1, :].abs()
            lf_diff = F.pad((lf_mag[:, 1:] - lf_mag[:, :-1]).abs(), (1, 0))
            ctx_pos = torch.stack([ev_e, lf_mag, lf_diff], dim=1)
            addr_scores = addr_scores + self.pos_prior_head(ctx_pos).squeeze(1)

        proto_r = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
        proto_i = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
        addr_logits = []
        smasks = intent_pred["seg_frame_masks"]
        for s in range(self.n_segments):
            sm = smasks[s].unsqueeze(0).expand(B, -1)
            addr_logits.append(addr_scores + torch.log(sm.clamp_min(1e-4)))
            st_r, st_i = self._stamp_one(
                f_frm, addr_scores, sm,
                intent_pred["active_prob"][:, s],
                intent_pred["regime_probs"][:, s, :],
                intent_pred["pol_prob"][:, s],
                B, device,
                reg_logits=intent_pred["regime_logits"][:, s, :],
            )
            proto_r = proto_r + st_r
            proto_i = proto_i + st_i

        res = self.res_head(feat)
        res_r = 0.5 * torch.tanh(res[:, 0]) * self.bin_std
        res_i = 0.5 * torch.tanh(res[:, 1]) * self.bin_std

        g = intent_pred["g_txt_prob"].view(B, 1, 1)
        M_ev = intent_pred["frame_mask"].view(B, 1, N_FRAME)
        gate_map = g * M_ev

        Y_ev_r = (1.0 - gate_map * rho) * S_ev.real + gate_map * (proto_r + res_r)
        Y_ev_i = (1.0 - gate_map * rho) * S_ev.imag + gate_map * (proto_i + res_i)
        Y = torch.complex(
            torch.cat([S[:, :2, :].real, Y_ev_r], dim=1),
            zero_edge_imag(torch.cat([S[:, :2, :].imag, Y_ev_i], dim=1)),
        )
        return {
            "x0_tilde": istft_1d(Y, win),
            "Y": Y,
            "Y_ev": torch.complex(Y_ev_r, Y_ev_i),
            "intent_pred": intent_pred,
            "addr_logits": torch.stack(addr_logits, dim=1),  # (B, S, 33)
        }


def balanced_intent_loss(
    pred: dict,
    tgt: dict,
    reg_weights: torch.Tensor,
    pos_weight_act: float = 2.0,
    focal_gamma: float = 1.5,
) -> torch.Tensor:
    l_g = F.binary_cross_entropy_with_logits(pred["g_txt_logit"], tgt["g_gt"])
    pw = torch.tensor([pos_weight_act], device=pred["active_logit"].device)
    l_a = F.binary_cross_entropy_with_logits(pred["active_logit"], tgt["a_gt"], pos_weight=pw)

    logits_r = pred["regime_logits"].reshape(-1, 3)
    target_r = tgt["r_gt"].reshape(-1)
    ce = F.cross_entropy(logits_r, target_r, weight=reg_weights, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits_r, target_r, reduction="none"))
    l_r = (((1.0 - pt) ** focal_gamma) * ce).mean()

    act_mask = tgt["a_gt"]
    l_p = (F.binary_cross_entropy_with_logits(pred["pol_logit"], tgt["p_gt"], reduction="none") * act_mask).sum() / act_mask.sum().clamp_min(1.0)
    return l_g + l_a + l_r + 0.5 * l_p


def compute_pos_loss(addr_logits: torch.Tensor, meta: dict, indices: np.ndarray, n_segments: int, device: torch.device) -> torch.Tensor:
    valid = meta["ev_valid"][indices]
    centers = meta["ev_center"][indices]
    losses = []
    for b in range(len(indices)):
        for j in range(valid.shape[1]):
            if not valid[b, j]:
                continue
            c = int(centers[b, j])
            s = min(n_segments - 1, int(c * n_segments / 128.0))
            f_gt = min(N_FRAME - 1, max(0, int(round(c / 4.0))))
            losses.append(F.cross_entropy(addr_logits[b, s].unsqueeze(0), torch.tensor([f_gt], device=device)))
    if not losses:
        return addr_logits.sum() * 0.0
    return torch.stack(losses).mean()


@torch.no_grad()
def sample_lsih_v2(
    host,
    plugin: LSIHExtremePluginV2,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    t_ca: int,
    device: torch.device,
    seed: int = 0,
    gain_mode: str = "soft",
    tau_ext: float = 0.35,
    tau_sub: float = 0.35,
    sharpen_active: float = 0.0,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    plugin.gain_mode = gain_mode
    plugin.tau_ext = float(tau_ext)
    plugin.tau_sub = float(tau_sub)
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    gens = []
    for i in range(0, len(qf_all), 128):
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = qf.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(qf, qm)
        x = torch.randn((B, 1, 128), device=device)
        x_bg = None
        x0_prev = None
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
                out = plugin(x0_hat, t, qf, qm)
                ip = out["intent_pred"]
                fm = ip["frame_mask"]
                if sharpen_active > 0.0:
                    fm = torch.where(fm >= sharpen_active, torch.ones_like(fm), torch.zeros_like(fm))
                g_p = ip["g_txt_prob"]
                if sharpen_active > 0.0:
                    g_p = (g_p >= 0.5).float()
                m_time = (fm.repeat_interleave(4, dim=1)[:, :128] * g_p.view(B, 1)).clamp(0.0, 1.0)
                x0_plugin = out["x0_tilde"]
                if x0_prev is not None:
                    lam_t = (ddim.one_minus_alpha_bar_sqrt[t] ** 2).view(B, 1)
                    x0_ev = lam_t * x0_plugin + (1.0 - lam_t) * x0_prev
                else:
                    x0_ev = x0_plugin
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


def pretrain_lsih(
    plugin: LSIHExtremePluginV2,
    qf_tr: torch.Tensor,
    qm_tr: torch.Tensor,
    tr_meta: dict,
    reg_weights: torch.Tensor,
    pos_weight_act: float,
    device: torch.device,
    epochs: int = 20,
    label: str = "",
) -> None:
    """Stage 1: pretrain ONLY txt_adapter + lsih with balanced Focal/CE loss."""
    params = list(plugin.txt_adapter.parameters()) + list(plugin.lsih.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = len(qf_tr)
    loader = DataLoader(TensorDataset(torch.arange(N)), batch_size=256, shuffle=True)
    for ep in range(1, epochs + 1):
        plugin.train()
        ls = []
        for (idx_b,) in loader:
            idx_np = idx_b.numpy()
            fb = qf_tr[idx_np].to(device)
            mb = qm_tr[idx_np].to(device)
            txt_h = plugin.txt_adapter(fb.float())
            pred = plugin.lsih(txt_h, ~mb)
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            loss = balanced_intent_loss(pred, tgt, reg_weights, pos_weight_act=pos_weight_act)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            ls.append(float(loss.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[{label} Stage1-LSIH] ep {ep:02d}/{epochs} bal_loss={np.mean(ls):.4f}", flush=True)


@torch.no_grad()
def print_recall_summary(plugin: LSIHExtremePluginV2, qf: torch.Tensor, qm: torch.Tensor, meta: dict, n: int, device: torch.device, label: str) -> None:
    plugin.eval()
    rps, rgs, aps, ags = [], [], [], []
    for i in range(0, n, 256):
        fb, mb = qf[i : i + 256].to(device), qm[i : i + 256].to(device)
        ip = plugin.lsih(plugin.txt_adapter(fb.float()), ~mb)
        tgt = build_lsih_targets(meta, np.arange(i, min(i + 256, n)), "segment", 3, N_FRAME, device)
        rps.append(ip["regime_probs"].argmax(-1).cpu().numpy())
        rgs.append(tgt["r_gt"].cpu().numpy())
        aps.append(ip["active_prob"].cpu().numpy())
        ags.append(tgt["a_gt"].cpu().numpy())
    rp, rg = np.concatenate(rps).ravel(), np.concatenate(rgs).ravel()
    ap, ag = np.concatenate(aps).ravel(), np.concatenate(ags).ravel()
    recs = [float((rp[rg == c] == c).mean()) for c in (0, 1, 2)]
    print(
        f"[{label} LSIH Test Recall] none={recs[0]:.3f} sub={recs[1]:.3f} ext={recs[2]:.3f} "
        f"| active_prob(gt=1) median={np.median(ap[ag==1]):.3f}, mean(gt=0)={ap[ag==0].mean():.3f}",
        flush=True,
    )


def run_precip_v2(device: torch.device, device_str: str) -> dict:
    print("\n================ PRECIP-PURE: LSIH v2 (2-Stage Balanced + PosRefine + Boundary) ================", flush=True)
    DATA = ROOT / "data" / "trace-precip"
    CACHE = DATA / "qwen_cache_pure"
    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])

    tr_caps = strip_appended_cues([str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)[:6000]])
    te_caps = strip_appended_cues([str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)])
    tr_x = np.load(DATA / "train_ts.npy")[:6000].astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_meta_raw = {k: v[:6000] for k, v in np.load(DATA / "train_meta_gt.npz").items()}
    te_meta_raw = dict(np.load(DATA / "test_meta_gt.npz"))
    tr_meta = add_ev_regime_to_meta(tr_meta_raw)
    te_meta = add_ev_regime_to_meta(te_meta_raw)

    q_tr = torch.load(CACHE / "train6k.pt", map_location="cpu", weights_only=False)
    q_te = torch.load(CACHE / "test1k.pt", map_location="cpu", weights_only=False)
    qf_tr, qm_tr = q_tr["feats"], q_tr["masks"]
    qf_te, qm_te = q_te["feats"], q_te["masks"]

    # Load saved host
    diff_cfg, cond_cfg = build_configs(device_str)
    host = SynthEXVerbalTSQwen(diff_cfg, cond_cfg, qwen_dim=1024)
    host.load_state_dict(torch.load(CKPT_ROOT / "precip_pure" / "host.pt", map_location=device, weights_only=False))
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # Train evaluators (same seed as eval_lsih_gain_sharpening.py)
    torch.manual_seed(0)
    tr_ids, tr_mask, vocab = tokenize_text(tr_caps)
    te_ids, te_mask, _ = tokenize_text(te_caps, vocab=vocab)
    cttp = SynthEXCTTP(vocab_size=len(vocab), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    c_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_ids), torch.from_numpy(tr_mask)), batch_size=256, shuffle=True, drop_last=True)
    for _ in range(18):
        cttp.train()
        for xb, ib, mb in c_loader:
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt = extract_trace_targets(tr_meta_raw)
    te_gt = extract_trace_targets(te_meta_raw)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    a_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True)
    for _ in range(20):
        attr.train()
        for xb, tb, rb in a_loader:
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    # Build LSIH v2 plugin
    knpz = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    torch.manual_seed(0)
    plugin = LSIHExtremePluginV2(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
        use_pos_refine=True,
    ).to(device)

    # Class weights for [73.3%, 21.4%, 5.3%]
    reg_weights = torch.tensor([1.0, 2.2, 4.5], device=device)
    pretrain_lsih(plugin, qf_tr, qm_tr, tr_meta, reg_weights, pos_weight_act=2.5, device=device, epochs=25, label="Precip-Pure")
    print_recall_summary(plugin, qf_te, qm_te, te_meta, len(te_x), device, "Precip-Pure Stage1")

    # Stage 2: Joint training with lower LR on LSIH + PosRefine l_pos + sub overshoot penalty
    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), qf_tr, qm_tr, 20, 2, device)
    lsih_ids = set(id(p) for p in list(plugin.txt_adapter.parameters()) + list(plugin.lsih.parameters()))
    base_params = [p for p in plugin.parameters() if id(p) not in lsih_ids]
    lsih_params = [p for p in plugin.parameters() if id(p) in lsih_ids]
    opt_p = torch.optim.AdamW([
        {"params": base_params, "lr": 2.5e-4},
        {"params": lsih_params, "lr": 5e-5},
    ], weight_decay=1e-4)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=20)
    p_loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    tr_x_flat = tr_x[:, :, 0]
    raw_sev_norm = (8.0 - mu) / sd

    for ep in range(1, 21):
        plugin.train()
        tot_l, pos_l = [], []
        for xh_b, t_b, idx_b in p_loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = balanced_intent_loss(out["intent_pred"], tgt, reg_weights, pos_weight_act=2.5)
            l_pos = compute_pos_loss(out["addr_logits"], tr_meta, idx_np, 3, device)

            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            only_sub = ((tgt["r_gt"] == 1).any(dim=1) & (~(tgt["r_gt"] == 2).any(dim=1))).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            # Sub-overshoot boundary penalty (don't push sub samples past 8.0 mm/hr!)
            pred_max_ev = (x0_tilde * m_time + (-1e4) * (1.0 - m_time)).amax(dim=1)
            l_sub_bnd = (only_sub * F.relu(pred_max_ev - raw_sev_norm)).sum() / only_sub.sum().clamp_min(1.0)
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)

            loss = l_wav + 0.5 * l_ext_pk + 0.3 * l_sub_bnd + 0.5 * l_bg + 0.5 * l_int + 0.1 * l_pos
            opt_p.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt_p.step()
            tot_l.append(float(loss.detach())); pos_l.append(float(l_pos.detach()))
        sched_p.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Precip Stage2] ep {ep:02d}/20 loss={np.mean(tot_l):.4f} l_pos={np.mean(pos_l):.4f}", flush=True)
    print_recall_summary(plugin, qf_te, qm_te, te_meta, len(te_x), device, "Precip-Pure Stage2")

    # Save v2 checkpoint
    ds_out = OUT / "precip_pure"
    ds_out.mkdir(parents=True, exist_ok=True)
    torch.save(plugin.state_dict(), ds_out / "lsih_v2.pt")

    # Eval helper
    @torch.no_grad()
    def _emb_ts(arr):
        return np.concatenate([cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(arr), 256)], axis=0)

    @torch.no_grad()
    def _emb_txt(ids, mask):
        return np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)

    ref_ts, ref_txt = _emb_ts(tr_x[:, :, 0]), _emb_txt(tr_ids, tr_mask)
    mu_f, cov_f = stats(ref_ts)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    te_txt_emb = _emb_txt(te_ids, te_mask)

    def _eval(name, arr):
        g_ts = _emb_ts(arr)
        cttp_s = float(np.mean(np.sum(g_ts * te_txt_emb, axis=-1)) * 100.0)
        fid_s = frechet_distance(mu_f, cov_f, *stats(g_ts))
        jftsd_s = frechet_distance(mu_j, cov_j, *stats(np.concatenate([g_ts, te_txt_emb], axis=1)))
        with torch.no_grad():
            ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        gt_reg = te_gt["seg_reg"]
        accr_all = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == gt_reg).mean()))
        ext_hit = float((pr[gt_reg == 2] == 2).mean())
        sub_comp = float((pr[gt_reg == 1] == 1).mean())
        ftr = float((pr[gt_reg == 0] > 0).mean())
        phys = eval_physics(arr, te_meta["raw_ts"], te_meta, mu, sd)
        # Also overshoot/undershoot
        gen_raw = arr * sd + mu
        gt_max = te_meta["raw_ts"].max(axis=1)
        sub_m = (gt_max > 2.0) & (gt_max < 8.0)
        ext_m = gt_max >= 8.0
        sub_ov = float(np.mean(gen_raw[sub_m].max(1) >= 8.0))
        ext_un = float(np.mean(gen_raw[ext_m].max(1) < 8.0))
        d = {
            "CTTP": cttp_s, "J-FTSD": jftsd_s, "FID": fid_s,
            "ACCR-All": accr_all, "Extreme-Hit": ext_hit, "Sub-Compliance": sub_comp, "FTR": ftr,
            "Sub-Overshoot": sub_ov, "Ext-Undershoot": ext_un, **phys,
        }
        print(
            f"[Precip-V2][{name}] CTTP={cttp_s:.2f} J-FTSD={jftsd_s:.3f} FID={fid_s:.3f} "
            f"ACCR={accr_all:.4f} Ext-Hit={ext_hit:.4f} Sub-Comp={sub_comp:.4f} FTR={ftr:.4f} "
            f"Seg-Acc={phys['Seg-Acc']:.4f} Amp-MAE={phys['Peak-Amp-MAE']:.2f} POT-W1={phys['POT-Tail-W1']:.3f} "
            f"SubOv={sub_ov:.3f} ExtUn={ext_un:.3f}",
            flush=True,
        )
        return d

    res = {}
    for lbl, kw in [
        ("v2_soft", {"gain_mode": "soft", "sharpen_active": 0.0}),
        ("v2_thresh0.35", {"gain_mode": "thresh", "tau_ext": 0.35, "tau_sub": 0.35, "sharpen_active": 0.0}),
        ("v2_thresh0.35_act0.45", {"gain_mode": "thresh", "tau_ext": 0.35, "tau_sub": 0.35, "sharpen_active": 0.45}),
    ]:
        gen = sample_lsih_v2(host, plugin, qf_te, qm_te, 20, device, seed=0, **kw)
        res[lbl] = _eval(lbl, gen)
    (ds_out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_synthex_v2(device: torch.device) -> dict:
    print("\n================ SYNTH-EX: LSIH v2 (2-Stage Balanced + PosRefine + Boundary) ================", flush=True)
    DATA = ROOT / "data" / "synth-ex"
    QWEN_CACHE = DATA / "qwen_cache"
    ckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    tr_x_1c = np.transpose(tr_x, (0, 2, 1))
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    te_caps = [str(c) for c in np.load(DATA / "test_id_text_caps.npy", allow_pickle=True)]
    te_meta = dict(np.load(DATA / "test_id_meta_gt.npz"))
    q_te = torch.load(QWEN_CACHE / "test_id.pt", map_location="cpu", weights_only=False)
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    torch.manual_seed(0)
    plugin = LSIHExtremePluginV2(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
        use_pos_refine=True,
    ).to(device)

    reg_weights = torch.tensor([1.0, 1.3, 2.5], device=device)
    pretrain_lsih(plugin, q_tr["feats"], q_tr["masks"], tr_meta, reg_weights, pos_weight_act=1.3, device=device, epochs=20, label="Synth-EX")
    print_recall_summary(plugin, q_te["feats"], q_te["masks"], te_meta, len(te_caps), device, "Synth-EX Stage1")

    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, tr_x_1c, q_tr["feats"], q_tr["masks"], 20, 1, device)
    lsih_ids = set(id(p) for p in list(plugin.txt_adapter.parameters()) + list(plugin.lsih.parameters()))
    base_params = [p for p in plugin.parameters() if id(p) not in lsih_ids]
    lsih_params = [p for p in plugin.parameters() if id(p) in lsih_ids]
    opt = torch.optim.AdamW([
        {"params": base_params, "lr": 2.5e-4},
        {"params": lsih_params, "lr": 5e-5},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    tr_x_flat = tr_x[:, :, 0]

    for ep in range(1, 21):
        plugin.train()
        tot_l, pos_l = [], []
        for xh_b, t_b, idx_b in loader:
            xh_b, t_b = xh_b.to(device), t_b.to(device)
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b, t_b, q_tr["feats"][idx_np].to(device), q_tr["masks"][idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = balanced_intent_loss(out["intent_pred"], tgt, reg_weights, pos_weight_act=1.3)
            l_pos = compute_pos_loss(out["addr_logits"], tr_meta, idx_np, 3, device)

            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            only_sub = ((tgt["r_gt"] == 1).any(dim=1) & (~(tgt["r_gt"] == 2).any(dim=1))).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            sub_pk = ((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1)
            l_sub_bnd = (only_sub * F.relu(sub_pk - (THETA_EXT - 0.15))).sum() / only_sub.sum().clamp_min(1.0)

            S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
            Y_ev = out["Y_ev"]
            M_spec = out["intent_pred"]["frame_mask"].unsqueeze(1)
            denom = (M_spec.sum() * 15.0).clamp_min(1.0)
            l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)

            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.4 * l_sub_bnd + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int + 0.1 * l_pos
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
            tot_l.append(float(loss.detach())); pos_l.append(float(l_pos.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Synth-EX Stage2] ep {ep:02d}/20 loss={np.mean(tot_l):.4f} l_pos={np.mean(pos_l):.4f}", flush=True)
    print_recall_summary(plugin, q_te["feats"], q_te["masks"], te_meta, len(te_caps), device, "Synth-EX Stage2")

    ds_out = OUT / "synthex"
    ds_out.mkdir(parents=True, exist_ok=True)
    torch.save(plugin.state_dict(), ds_out / "lsih_v2.pt")

    res = {}
    for lbl, kw in [
        ("v2_soft", {"gain_mode": "soft", "sharpen_active": 0.0}),
        ("v2_thresh0.35", {"gain_mode": "thresh", "tau_ext": 0.35, "tau_sub": 0.35, "sharpen_active": 0.0}),
        ("v2_thresh0.35_act0.5", {"gain_mode": "thresh", "tau_ext": 0.35, "tau_sub": 0.35, "sharpen_active": 0.5}),
    ]:
        gen = sample_lsih_v2(host, plugin, q_te["feats"], q_te["masks"], 20, device, seed=0, **kw)
        dist = eval_cttp_and_jftsd(gen, te_caps, device)
        accr = eval_accr(gen, te_meta, device)
        res[lbl] = {**dist, **accr}
        print(
            f"[Synth-EX-V2][{lbl}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} "
            f"ACCR={accr['ACCR-All']:.4f} (Seg={accr['ACCR-Seg']:.4f}, Reg={accr['ACCR-Regime']:.4f}, Bg={accr['ACCR-Bg']:.4f}) "
            f"Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f} FTR={accr['False-Trigger-Rate']:.4f}",
            flush=True,
        )
    (ds_out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    res_p = run_precip_v2(device, device_str)
    res_s = run_synthex_v2(device)
    (OUT / "all_results.json").write_text(json.dumps({"precip_pure": res_p, "synthex": res_s}, indent=2), encoding="utf-8")
    print(f"\nSaved all results to {OUT / 'all_results.json'}", flush=True)


if __name__ == "__main__":
    main()
