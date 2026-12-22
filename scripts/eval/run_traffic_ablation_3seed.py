"""3-seed (0, 7, 42) component ablation on real-world Traffic (VerbalTS):
  1. VerbalTS (Host)
  2. VerbalTS + SpecEX (Final)
  3. w/o f<=1 Freeze (Unified17BinPlugin: all 17 STFT bins f=0..16 edited in same 2D injector, NO f<=1 freeze)
  4. w/o AWFG (single-step edit at step=0 only, no closed-loop write-back)
  5. w/o LSIH (uniform M_spec = 1 across all 33 frames)

Also measures paired host low-frequency preservation r_{f<=1} (seed=0).
Saves results to outputs/traffic_ablation_3seed.json.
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

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
for p in ("src", "scripts", "scripts/train", "scripts/eval", "scripts/archive", "scripts/kernels"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from plugin.lsih import build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import N_FRAME, istft_1d, make_hann, stft_1d, zero_edge_imag
from run_real_3seed_eval import METRICS, SEEDS, eval_nonneg, train_evaluators
from run_transport_lsih_unified import add_transport_regime
from train_eval_tdconv_real_both import cache_verbalts_endpoints_real, summarize
from train_eval_vanilla_tdconv import compute_rf_le1
from train_eval_wo_freeze_unified17 import Unified17BinPlugin
from train_lsih_kernel_fix import KernelFixLSIHPlugin, compute_kernel_topo_loss
from train_plugin import build_time_event_mask, compute_bin_std
from train_verbalts_qwen_host import SynthEXVerbalTSQwen
from tune_real_3axis_val import make_stamp_wrapper

OUT_JSON = ROOT / "outputs" / "traffic_ablation_3seed.json"
OUT_CKPT = ROOT / "outputs" / "traffic18k_wo_freeze_17bin" / "plugin.pt"


@torch.no_grad()
def sample_traffic_variant(
    host: SynthEXVerbalTSQwen,
    plugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    device: torch.device,
    variant: str,
    seed: int,
) -> np.ndarray:
    """variant in {'host', 'specex', 'wo_freeze_17bin', 'wo_awfg', 'wo_lsih'}."""
    torch.manual_seed(seed)
    host.eval(); plugin.eval()
    tau_ext, t_ext, t_sub, temp_k, gain_scale = 0.25, 2, 1, 1.0, 1.3
    t_ca = 0 if variant == "wo_awfg" else 20
    if variant == "wo_awfg":
        t_ext, t_sub = -1, -1
    plugin.gain_mode = "thresh"
    plugin.tau_ext = tau_ext
    plugin.tau_sub = tau_ext
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)

    orig_stamp = plugin._stamp_one_kfix
    plugin._stamp_one_kfix = make_stamp_wrapper(plugin, temp_k, gain_scale)
    gens = []
    try:
        for i in range(0, len(qf_all), 128):
            qf = qf_all[i : i + 128].to(device)
            qm = qm_all[i : i + 128].to(device)
            B = qf.shape[0]
            tp = tp_single.unsqueeze(0).expand(B, -1)
            tokens, pad = host.attr_en(qf, qm)
            x = torch.randn((B, 1, 128), device=device)
            E_prev = None
            for step in range(host.generator.num_steps - 1, -1, -1):
                noise = torch.randn_like(x)
                t = torch.full((B,), step, device=device, dtype=torch.long)
                attr_emb = host.cond_projector(tokens, t, pad)
                pn, _ = host.generator.predict_noise(x, tp, attr_emb, t)
                x0_hat = ddim.predict_x0(x, pn, t)[:, 0, :]
                if variant != "host" and step <= t_ca:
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
                    if variant == "wo_lsih":
                        M_spec = torch.ones((B, 1, N_FRAME), device=device)
                    else:
                        M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)

                    S_hat = stft_1d(x0_hat, win)
                    if variant == "wo_freeze_17bin":
                        # TRUE 17-bin unfrozen inference: uses ALL 17 edited bins (f=0..16)!
                        E_cur = out["Y"]
                        E_all = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                        Y_full = M_spec * E_all + (1.0 - M_spec) * S_hat
                        Y_full = torch.complex(Y_full.real, zero_edge_imag(Y_full.imag))
                        x0_tilde = istft_1d(Y_full, win)
                        E_prev = Y_full
                    else:
                        E_cur = out["Y_ev"]
                        E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                        Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_hat[:, 2:, :]
                        Y_full = torch.complex(
                            torch.cat([S_hat[:, :2, :].real, Y_ev.real], dim=1),
                            zero_edge_imag(torch.cat([S_hat[:, :2, :].imag, Y_ev.imag], dim=1)),
                        )
                        x0_hp = istft_1d(Y_full, win)
                        # MainLobe projection (same as Traffic Table 2 config)
                        delta = x0_hp - x0_hat
                        idx_pk = delta.abs().argmax(dim=1, keepdim=True)
                        pk_val = delta.gather(1, idx_pk)
                        sgn = torch.where(pk_val >= 0, torch.ones_like(pk_val), -torch.ones_like(pk_val))
                        x0_tilde = x0_hat + sgn * torch.clamp(sgn * delta, min=0.0)
                        E_prev = Y_ev

                    if step == 0:
                        x = x0_tilde.unsqueeze(1)
                        continue
                    ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                    omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                    eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                    x = ddim.reverse(x, eff_noise, t, noise, is_determin=False)
                else:
                    x = ddim.reverse(x, pn, t, noise, is_determin=False)
            gens.append(x[:, 0, :].cpu().numpy())
    finally:
        plugin._stamp_one_kfix = orig_stamp
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); np.random.seed(0)
    ddir = ROOT / "data/traffic-18k"
    info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
    tr_x = np.load(ddir / "train_ts.npy").astype(np.float32)
    te_x = np.load(ddir / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(ddir / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(ddir / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_transport_regime(dict(np.load(ddir / "train_meta_gt.npz")))
    te_meta = dict(np.load(ddir / "test_meta_gt.npz"))
    qc_tr = torch.load(ddir / "qwen_cache/train.pt", map_location="cpu", weights_only=False)
    qc_te = torch.load(ddir / "qwen_cache/test.pt", map_location="cpu", weights_only=False)
    qf_tr, qm_tr = qc_tr["feats"], qc_tr["masks"]
    qf_te, qm_te = qc_te["feats"], qc_te["masks"]

    cttp, attr, _ets, mu_j, cov_j, te_txt, te_ids, te_m, te_gt = train_evaluators(
        tr_x, tr_caps, te_caps, tr_meta, te_meta, device
    )

    hckpt = torch.load(ROOT / "outputs/traffic18k_verbalts_host/best.pt", map_location=device, weights_only=False)
    vhost = SynthEXVerbalTSQwen(hckpt["diff_cfg"], hckpt["cond_cfg"], qwen_dim=hckpt.get("qwen_dim", 1024)).to(device)
    vhost.load_state_dict(hckpt["model"]); vhost.eval()
    for p in vhost.parameters():
        p.requires_grad_(False)

    knpz = np.load(ROOT / "outputs/traffic18k_kernels/unit_kernels_15x9.npz")
    bs_15 = compute_bin_std(tr_meta["r_gt"], device)
    kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)
    vplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"],
        kernel_pol=knpz["polarity"], kernel_topo=kt, bin_std=bs_15,
        txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    vplug.load_state_dict(torch.load(ROOT / "outputs/traffic18k_kfix/lsih_kfix.pt", map_location=device, weights_only=False))
    vplug.eval()

    # Train Unified17BinPlugin (true w/o f<=1 Freeze) on Traffic
    tr_flat = tr_x[:, :, 0]
    win = make_hann(device)
    with torch.no_grad():
        S_tr_all = stft_1d(torch.from_numpy(tr_flat[:4096]).to(device), win)
        bin_std_17 = S_tr_all.abs().std(dim=(0, 2)).clamp_min(1e-3)
    plug_17 = Unified17BinPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"],
        kernel_pol=knpz["polarity"], kernel_topo=kt, bin_std=bs_15,
        bin_std_17=bin_std_17,
        txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)

    vx0, vt, vidx = cache_verbalts_endpoints_real(vhost, tr_flat, qf_tr, qm_tr, True, None, None, 20, device)
    opt = torch.optim.AdamW(plug_17.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
    loader = DataLoader(TensorDataset(vx0, vt, vidx), batch_size=128, shuffle=True)
    for ep in range(1, 16):
        plug_17.train()
        tot_l = []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plug_17(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            l_topo = compute_kernel_topo_loss(out["k_logits"], plug_17.kernel_topo, tr_meta, idx_np, device)
            x0_tilde = out["x0_tilde"]
            l_wav = F.l1_loss(x0_tilde, x0_gt) + 0.5 * F.mse_loss(x0_tilde, x0_gt)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            S_gt = stft_1d(x0_gt, win)
            Y_all = out["Y"]
            l_spec = ((Y_all.real - S_gt.real).abs().mean() + (Y_all.imag - S_gt.imag).abs().mean() + (Y_all.abs() - S_gt.abs()).abs().mean())
            loss = l_wav + 0.5 * l_diff + 0.5 * l_spec + 0.5 * l_int + 0.5 * l_topo
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plug_17.parameters(), 1.0); opt.step()
            tot_l.append(float(loss.detach()))
        sched.step()
        if ep in (1, 5, 10, 15):
            print(f"[Traffic-Unified17] ep {ep:02d}/15 loss={np.mean(tot_l):.4f}", flush=True)
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(plug_17.state_dict(), OUT_CKPT)
    plug_17.eval()

    # Evaluate all 5 variants (3 seeds + r_f<=1)
    variants = [
        ("VerbalTS", "host", vplug),
        ("SpecEX", "specex", vplug),
        ("wo_f_freeze", "wo_freeze_17bin", plug_17),
        ("wo_awfg", "wo_awfg", vplug),
        ("wo_lsih", "wo_lsih", vplug),
    ]
    res = {}
    arr_host_s0 = None
    for label, vname, pl in variants:
        per_seed = []
        r_f = 1.0
        for s in SEEDS:
            arr = sample_traffic_variant(vhost, pl, qf_te, qm_te, device, vname, s)
            if s == 0:
                if vname == "host":
                    arr_host_s0 = arr
                else:
                    r_f = compute_rf_le1(arr, arr_host_s0, device)
            r = eval_nonneg(arr, te_meta, te_gt, _ets, attr, mu_j, cov_j, te_txt, mu, sd, thr, False, device)
            per_seed.append({m: float(r[m]) for m in METRICS})
        d = summarize(per_seed)
        d["r_f_le1"] = float(r_f)
        res[label] = d
        m, sd_d = d["mean"], d["std"]
        print(
            f"[{label:12s}] CTTP={m['CTTP']:.2f}±{sd_d['CTTP']:.2f} | J={m['J-FTSD']:.3f}±{sd_d['J-FTSD']:.3f} | "
            f"ACCR={m['ACCR-All']:.4f}±{sd_d['ACCR-All']:.4f} | Ext={m['Ext-Hit']:.3f}±{sd_d['Ext-Hit']:.3f} | "
            f"Seg={m['Seg-Acc']:.3f}±{sd_d['Seg-Acc']:.3f} | Amp={m['Amp-MAE']:.4f}±{sd_d['Amp-MAE']:.4f} | r_f<=1={r_f:.3f}",
            flush=True,
        )
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
