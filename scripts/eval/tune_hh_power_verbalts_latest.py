"""Item 1: Strict val-only tuning of VerbalTS-Qwen3 on HH-POWER-16k with latest modules:
  - t_on in {12, 20}, fb in {fixed_1.0, awfg_0.6, awfg_0.85}, kappa_g in {1.0, 1.3}
  - mainlobe in {False, True}, clip_zero in {False, True}
  - Selects single val winner by 3-axis score and evaluates once on test (1,000, seed=0).
"""

from __future__ import annotations

import json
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

from eval_tcep_bench import acf_vec
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_pure_nonmorph_precip import encode_qwen
from run_t2s_real_all import add_transport_regime
from sweep_feedback_and_tca import _compute_gamma, _mainlobe_proj
from synthex.eval_models import SynthEXCTTP, tokenize_text
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen
from tune_t2s_real_val import compute_window_extrinsic, make_gain_stamp, score_3axis


@torch.no_grad()
def sample_verbalts_hh_cfg(
    host, plugin, qf_all, qm_all, device,
    t_on: int, fb_mode: str, fb_param: float, kappa_g: float,
    mainlobe: bool, tau_ext: float = 0.25, temp_k: float = 0.25,
    t_ext: int = 2, t_sub: int = 1, seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval(); plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = tau_ext
    plugin.tau_sub = tau_ext
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)
    orig_stamp = plugin._stamp_one_kfix
    plugin._stamp_one_kfix = make_gain_stamp(plugin, temp_k, kappa_g)
    gens = []
    try:
        for i in range(0, len(qf_all), 128):
            qf = qf_all[i : i + 128].to(device)
            qm = qm_all[i : i + 128].to(device)
            B = qf.shape[0]
            tp = tp_single.unsqueeze(0).expand(B, -1)
            tokens, pad = host.attr_en(qf, qm)
            x = torch.randn((B, 1, 128), device=device)
            x_bg = None
            E_prev = None
            for step in range(host.generator.num_steps - 1, -1, -1):
                noise = torch.randn_like(x)
                t = torch.full((B,), step, device=device, dtype=torch.long)
                attr_emb = host.cond_projector(tokens, t, pad)
                pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
                x0_hat = ddim.predict_x0(x, pred_noise, t)[:, 0, :]
                if step <= t_on:
                    if x_bg is None:
                        x_bg = x.clone()
                    pn_bg, _ = host.generator.predict_noise(x_bg, tp, attr_emb, t)
                    x0_bg = ddim.predict_x0(x_bg, pn_bg, t)[:, 0, :]
                    x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=False)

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
                    M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)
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
                        x0_tilde = _mainlobe_proj(x0_tilde, x0_bg)
                    E_prev = Y_ev
                    if step == 0:
                        x = x0_tilde.unsqueeze(1)
                        continue
                    ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                    omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                    eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                    gamma = _compute_gamma(fb_mode, fb_param, x0_tilde, x0_hat)
                    blended_noise = (1.0 - gamma) * pred_noise + gamma * eff_noise
                    x = ddim.reverse(x, blended_noise, t, noise, is_determin=False)
                else:
                    x = ddim.reverse(x, pred_noise, t, noise, is_determin=False)
            gens.append(x[:, 0, :].cpu().numpy())
    finally:
        plugin._stamp_one_kfix = orig_stamp
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT / "data" / "hh-power-16k"
    info = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])

    tr_x = np.load(data_dir / "train_ts.npy").astype(np.float32)
    va_x = np.load(data_dir / "val_ts.npy").astype(np.float32)
    te_x = np.load(data_dir / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(data_dir / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(data_dir / "val_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(data_dir / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_transport_regime(dict(np.load(data_dir / "train_meta_gt.npz")))
    va_meta, te_meta = dict(np.load(data_dir / "val_meta_gt.npz")), dict(np.load(data_dir / "test_meta_gt.npz"))
    qf_va, qm_va = encode_qwen(va_caps, data_dir / "qwen_cache" / "val.pt", device, max_len=48)
    qf_te, qm_te = encode_qwen(te_caps, data_dir / "qwen_cache" / "test.pt", device, max_len=48)

    hckpt = torch.load(ROOT / "outputs" / "hh_power_verbalts_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(hckpt["diff_cfg"], hckpt["cond_cfg"], qwen_dim=hckpt["qwen_dim"])
    host.load_state_dict(hckpt["model"]); host.to(device); host.eval()

    knpz = np.load(ROOT / "outputs" / "hh_power_kernels" / "unit_kernels_15x9.npz")
    bs = compute_bin_std(tr_meta["r_gt"], device)
    plug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug.load_state_dict(torch.load(ROOT / "outputs" / "hh_power_kfix" / "lsih_kfix.pt", map_location=device, weights_only=False))
    plug.eval()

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
    tr_gt, va_gt, te_gt = extract_transport_targets(tr_meta), extract_transport_targets(va_meta), extract_transport_targets(te_meta)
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
    def _eval(arr: np.ndarray, ref_arr: np.ndarray, meta_d: dict, gt_d: dict, txt_emb: np.ndarray, do_clip: bool) -> dict:
        if do_clip:
            arr = (np.maximum(arr * sd + mu, 0.0) - mu) / sd
        gts = _ets(arr)
        cttp_s = float(np.mean(np.sum(gts * txt_emb, axis=1)) * 100.0)
        jftsd = float(frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, txt_emb], axis=1))))
        fid = float(frechet_distance(mu_t, cov_t, *stats(gts)))
        ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
        accr = float(0.5 * ((ao["seg_topo_logits"].argmax(-1).cpu().numpy() == gt_d["seg_topo"]).mean() + (ao["seg_reg_logits"].argmax(-1).cpu().numpy() == gt_d["seg_reg"]).mean()))
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(ref_arr))))
        ex = compute_window_extrinsic(arr, meta_d["raw_ts"].astype(np.float32), meta_d, mu, sd, thr)
        return {"ACF-MAE": acf_m, "FID": fid, **ex, "CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr}

    # Val Host
    tp_s = torch.arange(128, dtype=torch.float32, device=device)
    torch.manual_seed(0)
    v0_va = np.concatenate([host.sample_ddim((len(qf_va[i:i+128]), 1, 128), tp_s.unsqueeze(0).expand(len(qf_va[i:i+128]), -1), qf_va[i:i+128].to(device), qm_va[i:i+128].to(device))[:, 0, :].cpu().numpy() for i in range(0, len(qf_va), 128)], axis=0)
    r0_va = _eval(v0_va, va_x[:, :, 0], va_meta, va_gt, va_txt, False)

    print("\n=== HH-POWER-16K VerbalTS VAL 3-AXIS TUNE (MainLobe / AWFG / kappa_g) ===", flush=True)
    recs = []
    for t_on in (12, 20):
        for fb_mode, fb_param in (("fixed", 1.0), ("awfg", 0.6), ("awfg", 0.85)):
            for kg in (1.0, 1.3):
                arr = sample_verbalts_hh_cfg(host, plug, qf_va, qm_va, device, t_on, fb_mode, fb_param, kg, mainlobe=True, seed=0)
                r = _eval(arr, va_x[:, :, 0], va_meta, va_gt, va_txt, False)
                sc = score_3axis(r, r0_va)
                cfg = {"t_on": t_on, "fb_mode": fb_mode, "fb_param": fb_param, "kappa_g": kg, "mainlobe": True, "clip_zero": False}
                recs.append({"cfg": cfg, "metrics": r, "score3": sc})
                print(f"  [t={t_on:2d} {fb_mode:5s}_{fb_param:.2f} kg={kg:.1f} ml=1] S3={sc:+.4f} | ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} Ext={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    best1 = max(recs, key=lambda x: x["score3"])["cfg"]
    for ml, cl in ((False, False), (True, True)):
        arr = sample_verbalts_hh_cfg(host, plug, qf_va, qm_va, device, best1["t_on"], best1["fb_mode"], best1["fb_param"], best1["kappa_g"], mainlobe=ml, seed=0)
        r = _eval(arr, va_x[:, :, 0], va_meta, va_gt, va_txt, cl)
        sc = score_3axis(r, r0_va)
        cfg = {**best1, "mainlobe": ml, "clip_zero": cl}
        recs.append({"cfg": cfg, "metrics": r, "score3": sc})
        print(f"  [ml={int(ml)} clip={int(cl)}] S3={sc:+.4f} | ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} Ext={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    wcfg = max(recs, key=lambda x: x["score3"])["cfg"]
    print(f"--> VAL WINNER [hh_power_16k VerbalTS]: {wcfg}", flush=True)

    v0_te = np.load(ROOT / "outputs" / "hh_power_verbalts_host" / "gen_test.npy").astype(np.float32)
    win_te = sample_verbalts_hh_cfg(host, plug, qf_te, qm_te, device, wcfg["t_on"], wcfg["fb_mode"], wcfg["fb_param"], wcfg["kappa_g"], mainlobe=wcfg["mainlobe"], seed=0)
    r_v0_te = _eval(v0_te, te_x[:, :, 0], te_meta, te_gt, te_txt, False)
    r_win_te = _eval(win_te, te_x[:, :, 0], te_meta, te_gt, te_txt, wcfg["clip_zero"])
    print("\n--- TEST [hh_power_16k VerbalTS] (seed=0) ---", flush=True)
    print(f"  [Host  ] ACF={r_v0_te['ACF-MAE']:.4f} FID={r_v0_te['FID']:.3f} Ext={r_v0_te['Ext-Hit']:.3f} Sub={r_v0_te['Sub-Comp']:.3f} dSev={r_v0_te['Delta-Sev']:+.3f} Seg={r_v0_te['Seg-Acc']:.3f} Amp={r_v0_te['Amp-MAE']:.4f} CTTP={r_v0_te['CTTP']:.2f} J={r_v0_te['J-FTSD']:.3f} ACCR={r_v0_te['ACCR-All']:.4f}", flush=True)
    print(f"  [Winner] ACF={r_win_te['ACF-MAE']:.4f} FID={r_win_te['FID']:.3f} Ext={r_win_te['Ext-Hit']:.3f} Sub={r_win_te['Sub-Comp']:.3f} dSev={r_win_te['Delta-Sev']:+.3f} Seg={r_win_te['Seg-Acc']:.3f} Amp={r_win_te['Amp-MAE']:.4f} CTTP={r_win_te['CTTP']:.2f} J={r_win_te['J-FTSD']:.3f} ACCR={r_win_te['ACCR-All']:.4f}", flush=True)

    out_p = ROOT / "outputs" / "hh_power_kfix" / "latest_val_tuned_results.json"
    out_p.write_text(json.dumps({"val_records": recs, "winner_cfg": wcfg, "test_host": r_v0_te, "test_winner": r_win_te}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
