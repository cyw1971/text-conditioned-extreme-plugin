"""Strict validation-set tuning for Precipitation (16k) KernelFix (zero retraining).

1. Sweeps (tau_ext, diff_lock) on val (1,500) at temp_k=0.25 using ValScore:
     ValScore = ACCR-All + 0.5 * ExtW + 0.5 * Seg-Acc - 0.5 * FID
2. Sweeps temp_k in {0.25, 0.50, 1.00} at the winning (tau_ext, diff_lock) on val.
3. Evaluates the SINGLE winning val configuration once on test (1,000) vs V0 (seed=0).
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "archive") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "archive"))
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_tcep_bench import acf_vec  # noqa: E402
from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, frechet_distance, stats  # noqa: E402
from plugin.stft_utils import N_FRAME, istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, encode_qwen  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_lsih_kernel_fix import KernelFixLSIHPlugin  # noqa: E402
from train_plugin import compute_bin_std  # noqa: E402
from train_real_kfix_v1 import compute_window_extrinsic  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS  # noqa: E402

DATA = ROOT / "data" / "trace-precip"
CACHE = DATA / "qwen_cache_aug"
OUT = ROOT / "outputs" / "precip_val_tune"


@torch.no_grad()
def sample_kfix_param(
    host: SynthEXVerbalTS,
    plugin: KernelFixLSIHPlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    caps: list[str],
    vocab: dict[str, int],
    device: torch.device,
    tau_ext: float = 0.35,
    t_ext: int = 4,
    t_sub: int = 1,
    sub_scale: float = 1.0,
    temp_k: float = 0.25,
    t_ca: int = 20,
    seed: int = 0,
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
    ids_all, mask_all, _ = tokenize_text(caps, vocab=vocab)

    # Monkey-patch softmax temperature cleanly via wrapper attribute
    orig_stamp = plugin._stamp_one_kfix
    import math

    def _stamp_temp(f_frm, addr_scores, mask_1d, active_p, reg_p, pol_p, B, dev, reg_logits=None, win=None):
        hw = plugin.w_loc // 2
        logits = addr_scores + torch.log(mask_1d.clamp_min(1e-4))
        p_tau = F.one_hot(logits.argmax(dim=-1), num_classes=N_FRAME).to(logits.dtype)
        h_s = plugin.seg_mlp((f_frm * p_tau.unsqueeze(1)).sum(dim=-1))
        k_logits = plugin.kernel_logits(h_s)
        is_pos = (plugin.kernel_pol == 1).float().unsqueeze(0)
        pol_prior = pol_p.unsqueeze(1) * is_pos + (1.0 - pol_p.unsqueeze(1)) * (1.0 - is_pos)
        w_k = F.softmax((k_logits + torch.log(pol_prior.clamp_min(1e-4))) / temp_k, dim=-1)
        dt_s = 2.0 * torch.tanh(plugin.phase_head(h_s)).view(B, 1, 1)
        gamma_s = plugin._soft_gain(plugin.gain_head(h_s).squeeze(-1), reg_p, reg_logits)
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

    plugin._stamp_one_kfix = _stamp_temp
    gens = []
    try:
        for i in range(0, len(qf_all), 128):
            qf = qf_all[i : i + 128].to(device)
            qm = qm_all[i : i + 128].to(device)
            B = qf.shape[0]
            tp = tp_single.unsqueeze(0).expand(B, -1)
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
                    x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=True)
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
    finally:
        plugin._stamp_one_kfix = orig_stamp
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])

    tr_x = np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32)
    va_x = np.load(DATA / "val_ts.npy")[:, :, 0].astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_ev_regime_to_meta(dict(np.load(DATA / "train_meta_gt.npz")))
    va_meta = dict(np.load(DATA / "val_meta_gt.npz"))
    te_meta = dict(np.load(DATA / "test_meta_gt.npz"))

    qf_va, qm_va = encode_qwen(va_caps, CACHE / "val1500.pt", device, max_len=64)
    qf_te, qm_te = encode_qwen(te_caps, CACHE / "test1k.pt", device, max_len=64)

    ckpt = torch.load(ROOT / "outputs/trace_verbalts_host/best.pt", map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    host.eval()

    knpz = np.load(ROOT / "outputs/trace_kernels/unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    k_topo = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)
    plugin = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=k_topo, bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(ROOT / "outputs/real_kernel_fix_v1/precipitation_16k/lsih_kfix.pt", map_location=device, weights_only=False))

    # Evaluators (same seed=0)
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

    tr_gt = extract_trace_targets(tr_meta)
    va_gt = extract_trace_targets(va_meta)
    te_gt = extract_trace_targets(te_meta)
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

    def _eval(arr: np.ndarray, gt_arr: np.ndarray, meta_d: dict, gt_d: dict, txt_emb: np.ndarray) -> dict:
        gts = _ets(arr)
        fid = frechet_distance(mu_t, cov_t, *stats(gts))
        jftsd = frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, txt_emb], axis=1)))
        cttp_s = float(np.mean(np.sum(gts * txt_emb, axis=-1)) * 100.0)
        with torch.no_grad():
            ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        accr = float(0.5 * ((pt == gt_d["seg_topo"]).mean() + (pr == gt_d["seg_reg"]).mean()))
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(gt_arr))))
        ex = compute_window_extrinsic(arr, meta_d["raw_ts"].astype(np.float32), meta_d, mu, sd, thr)
        score = accr + 0.5 * ex["Ext-Hit"] + 0.5 * ex["Seg-Acc"] - 0.5 * fid
        return {"ValScore": score, "ACF-MAE": acf_m, "FID": fid, **ex, "CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr}

    # Step 1: Sweep (tau_ext, diff_lock) on val at temp_k=0.25
    locks = [(4, 1, 1.0, "4_1"), (4, -1, 0.7, "4_0s"), (2, 1, 1.0, "2_1"), (6, 2, 1.0, "6_2")]
    val_records = []
    print("\n=== STEP 1: VAL SWEEP (tau_ext x diff_lock, temp_k=0.25) ===", flush=True)
    for tau in (0.25, 0.35, 0.45):
        for t_ext, t_sub, sub_s, lname in locks:
            arr = sample_kfix_param(host, plugin, qf_va, qm_va, va_caps, vocab, device, tau_ext=tau, t_ext=t_ext, t_sub=t_sub, sub_scale=sub_s, temp_k=0.25, seed=0)
            r = _eval(arr, va_x, va_meta, va_gt, va_txt)
            cfg = {"tau_ext": tau, "t_ext": t_ext, "t_sub": t_sub, "sub_scale": sub_s, "lock": lname, "temp_k": 0.25}
            val_records.append({"cfg": cfg, "metrics": r})
            print(f"  [tau={tau:.2f} lock={lname:4s} T=0.25] Score={r['ValScore']:.4f} | ExtW={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} dSev={r['Delta-Sev']:+.3f} FID={r['FID']:.3f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    best1 = max(val_records, key=lambda x: x["metrics"]["ValScore"])["cfg"]
    print(f"\nBest Step 1 on val: {best1}", flush=True)

    # Step 2: Sweep temp_k on val at winning (tau_ext, diff_lock)
    print("\n=== STEP 2: VAL SWEEP (temp_k) ===", flush=True)
    for temp_k in (0.50, 1.00):
        arr = sample_kfix_param(host, plugin, qf_va, qm_va, va_caps, vocab, device, tau_ext=best1["tau_ext"], t_ext=best1["t_ext"], t_sub=best1["t_sub"], sub_scale=best1["sub_scale"], temp_k=temp_k, seed=0)
        r = _eval(arr, va_x, va_meta, va_gt, va_txt)
        cfg = {**best1, "temp_k": temp_k}
        val_records.append({"cfg": cfg, "metrics": r})
        print(f"  [tau={cfg['tau_ext']:.2f} lock={cfg['lock']:4s} T={temp_k:.2f}] Score={r['ValScore']:.4f} | ExtW={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} dSev={r['Delta-Sev']:+.3f} FID={r['FID']:.3f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    winner = max(val_records, key=lambda x: x["metrics"]["ValScore"])
    wcfg = winner["cfg"]
    print(f"\n=== FINAL WINNER (selected on val): {wcfg} ===", flush=True)

    # Step 3: Evaluate V0 + single winning config on TEST (1,000)
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    te_ids, te_mask, _ = tokenize_text(te_caps, vocab=vocab)
    torch.manual_seed(0)
    vs = []
    with torch.no_grad():
        for i in range(0, len(te_caps), 128):
            ib = torch.from_numpy(te_ids[i : i + 128]).to(device)
            mb = torch.from_numpy(te_mask[i : i + 128]).to(device)
            vs.append(host.sample_ddim((ib.shape[0], 1, 128), tp_single.unsqueeze(0).expand(ib.shape[0], -1), ib, mb)[:, 0, :].cpu().numpy())
    v0_te = np.concatenate(vs, axis=0)
    r_v0 = _eval(v0_te, te_x, te_meta, te_gt, te_txt)

    win_te = sample_kfix_param(host, plugin, qf_te, qm_te, te_caps, vocab, device, tau_ext=wcfg["tau_ext"], t_ext=wcfg["t_ext"], t_sub=wcfg["t_sub"], sub_scale=wcfg["sub_scale"], temp_k=wcfg["temp_k"], seed=0)
    r_win = _eval(win_te, te_x, te_meta, te_gt, te_txt)

    print("\n=== TEST (1,000, seed=0) ===", flush=True)
    print(f"  [V0    ] ACF={r_v0['ACF-MAE']:.4f} FID={r_v0['FID']:.3f} ExtW={r_v0['Ext-Hit']:.3f} SubW={r_v0['Sub-Comp']:.3f} dSev={r_v0['Delta-Sev']:+.3f} Seg={r_v0['Seg-Acc']:.3f} Amp={r_v0['Amp-MAE']:.3f} CTTP={r_v0['CTTP']:.2f} J={r_v0['J-FTSD']:.3f} ACCR={r_v0['ACCR-All']:.4f}", flush=True)
    print(f"  [WINNER] ACF={r_win['ACF-MAE']:.4f} FID={r_win['FID']:.3f} ExtW={r_win['Ext-Hit']:.3f} SubW={r_win['Sub-Comp']:.3f} dSev={r_win['Delta-Sev']:+.3f} Seg={r_win['Seg-Acc']:.3f} Amp={r_win['Amp-MAE']:.3f} CTTP={r_win['CTTP']:.2f} J={r_win['J-FTSD']:.3f} ACCR={r_win['ACCR-All']:.4f}", flush=True)

    out_json = {"val_sweep": val_records, "winner_cfg": wcfg, "test_V0": r_v0, "test_winner": r_win}
    (OUT / "results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
