"""Scale-matched lightweight fine-tuning + val-only selection for T2S-Qwen3 across all 3 real-world datasets:
  - traffic_18k (cfg=1.5), hh_power_16k (cfg=1.0), precipitation_16k (cfg=1.0)
  - Collects train x0_hat at calibrated cfg_scale, fine-tunes lsih_kfix_t2s.pt -> lsih_kfix_t2s_ft.pt (15 ep)
  - Selects single val winner among {fixed_0.0, fixed_1.0, latent_z k=200} x {kg=1.3, 1.8} (MainLobe=True)
  - Evaluates once on test (seed=0) vs same-cfg Host -> outputs/t2s_real/ft_val_tuned_results.json
"""

from __future__ import annotations

import json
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

from eval_tcep_bench import acf_vec
from eval_trace_tcep import extract_trace_targets
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats
from plugin.lsih import build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_pure_nonmorph_precip import add_ev_regime_to_meta, encode_qwen
from run_t2s_real_all import add_transport_regime, cache_t2s_endpoints, compute_kernel_topo_loss, pool_qwen, sample_t2s_v0
from synthex.eval_models import SynthEXCTTP, tokenize_text
from test_t2s_precip_latent_awfg import sample_t2s_precip_aligned
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj
from tune_t2s_real_val import compute_window_extrinsic, score_3axis


def run_domain(key: str, data_dir: Path, cache_dir: Path, kern_npz: Path, is_precip: bool, cs: float, tau: float, clip_z: bool, device: torch.device) -> dict:
    print(f"\n==================== T2S SCALE-MATCHED FT [{key}] (cfg={cs:.1f}) ====================", flush=True)
    save_dir = ROOT / "outputs" / "t2s_real" / key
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
        max_len, c_tr, c_va, c_te = 64, "train.pt", "val1500.pt", "test1k.pt"
    else:
        tr_meta = add_transport_regime(dict(np.load(data_dir / "train_meta_gt.npz")))
        va_meta, te_meta = dict(np.load(data_dir / "val_meta_gt.npz")), dict(np.load(data_dir / "test_meta_gt.npz"))
        max_len, c_tr, c_va, c_te = 48, "train.pt", "val.pt", "test.pt"

    qf_tr, qm_tr = encode_qwen(tr_caps, cache_dir / c_tr, device, max_len=max_len)
    qf_va, qm_va = encode_qwen(va_caps, cache_dir / c_va, device, max_len=max_len)
    qf_te, qm_te = encode_qwen(te_caps, cache_dir / c_te, device, max_len=max_len)
    emb_tr, emb_va, emb_te = pool_qwen(qf_tr, qm_tr), pool_qwen(qf_va, qm_va), pool_qwen(qf_te, qm_te)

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

    ft_path = save_dir / "lsih_kfix_t2s_ft.pt"
    if ft_path.exists():
        plug.load_state_dict(torch.load(ft_path, map_location=device, weights_only=False))
        print(f"  Loaded existing FT checkpoint -> {ft_path}", flush=True)
    else:
        plug.load_state_dict(torch.load(save_dir / "lsih_kfix_t2s.pt", map_location=device, weights_only=False))
        print(f"  1. Collecting cfg={cs:.1f} host x0_hat on train...", flush=True)
        x0_tr, t_tr = cache_t2s_endpoints(host, ae, emb_tr, device, steps=50, cfg_scale=cs, t_ca=20)
        print("  2. Fine-tuning KernelFix plugin (15 epochs)...", flush=True)
        torch.manual_seed(0)
        win = make_hann(device)
        n = len(tr_x)
        idx_all = torch.arange(n, dtype=torch.long)
        tgts = build_lsih_targets(tr_meta, np.arange(n), "segment", 3, 33, torch.device("cpu"))
        ds = TensorDataset(
            idx_all, x0_tr, t_tr, torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_meta["b_gt"].astype(np.float32)),
            qf_tr, qm_tr, tgts["g_gt"], tgts["a_gt"], tgts["r_gt"], tgts["p_gt"],
        )
        loader = DataLoader(ds, batch_size=128, shuffle=True)
        epochs = 15
        opt = torch.optim.AdamW(plug.parameters(), lr=5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(1, epochs + 1):
            plug.train()
            ls = []
            for idx_b, xb, tb, gb, bb, qf, qm, g_gt, a_gt, r_gt, p_gt in loader:
                idx_np = idx_b.numpy()
                xb, tb, gb, bb, qf, qm = xb.to(device), tb.to(device), gb.to(device), bb.to(device), qf.to(device), qm.to(device)
                g_gt, a_gt, r_gt, p_gt = g_gt.to(device), a_gt.to(device), r_gt.to(device), p_gt.to(device)
                out = plug(xb, tb, qf, qm)
                l_int = lsih_intent_loss(out["intent_pred"], {"g_gt": g_gt, "a_gt": a_gt, "r_gt": r_gt, "p_gt": p_gt})
                S_gt, S_b = stft_1d(gb, win), stft_1d(bb, win)
                Y_ev = out["Y_ev"]
                diff = Y_ev - S_gt[:, 2:, :]
                loss_spec = (diff.real ** 2 + diff.imag ** 2).mean()
                Y_full = torch.complex(
                    torch.cat([S_b[:, :2, :].real, Y_ev.real], dim=1),
                    zero_edge_imag(torch.cat([S_b[:, :2, :].imag, Y_ev.imag], dim=1)),
                )
                x_rec = istft_1d(Y_full, win)
                loss_wav = F.smooth_l1_loss(x_rec, gb)
                loss_pk = F.smooth_l1_loss(x_rec.amax(dim=1), gb.amax(dim=1))
                l_topo = compute_kernel_topo_loss(out["k_logits"], plug.kernel_topo, tr_meta, idx_np, device)
                loss = loss_spec + 0.5 * loss_wav + 0.3 * loss_pk + 0.5 * l_int + 0.5 * l_topo
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(plug.parameters(), 1.0)
                opt.step()
                ls.append(float(loss.detach()))
            sched.step()
            if ep in (1, 5, 10, 15):
                print(f"    [FT ep {ep:2d}/{epochs}] loss={np.mean(ls):.4f}", flush=True)
        torch.save(plug.state_dict(), ft_path)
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

    v0_va = sample_t2s_v0(host, ae, emb_va, device, steps=50, cfg_scale=cs, seed=0)
    r0_va = _eval(v0_va, va_x[:, :, 0], va_meta, va_gt, va_txt, False)

    cands = [
        ("t12_fixed_0.0_kg1.3", 12, "none", 0.0, 1.0, 1.3),
        ("t12_fixed_0.0_kg1.8", 12, "none", 0.0, 1.0, 1.8),
        ("t20_fixed_1.0_kg1.3", 20, "fixed", 1.0, 1.0, 1.3),
        ("t30_z_l1.0_k200_kg1.3", 30, "latent_z", 1.0, 200.0, 1.3),
        ("t30_z_l1.0_k200_kg1.8", 30, "latent_z", 1.0, 200.0, 1.8),
    ]
    val_recs = []
    for tag, t_on, gsp, lam, k, kg in cands:
        arr, mg = sample_t2s_precip_aligned(host, ae, plug, emb_va, qf_va, qm_va, device, t_on, gsp, lam, k, cfg_scale=cs, kappa_g=kg, tau_ext=tau, seed=0)
        r = _eval(arr, va_x[:, :, 0], va_meta, va_gt, va_txt, clip_z)
        sc = score_3axis(r, r0_va)
        val_recs.append({"tag": tag, "cfg": {"cfg_scale": cs, "t_on": t_on, "gate_space": gsp, "lam": lam, "k_scale": k, "kappa_g": kg, "mainlobe": True, "clip_zero": clip_z}, "mean_gamma": mg, "metrics": r, "score3": sc})
        print(f"  [VAL {tag:22s}] S3={sc:+.4f} g={mg:.3f} | ACF={r['ACF-MAE']:.4f} FID={r['FID']:.3f} Ext={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    winner = max(val_recs, key=lambda x: x["score3"])
    wc = winner["cfg"]
    print(f"--> VAL WINNER [{key}]: {winner['tag']} (S3={winner['score3']:+.4f})", flush=True)

    v0_te = sample_t2s_v0(host, ae, emb_te, device, steps=50, cfg_scale=cs, seed=0)
    win_te, mg_te = sample_t2s_precip_aligned(host, ae, plug, emb_te, qf_te, qm_te, device, wc["t_on"], wc["gate_space"], wc["lam"], wc["k_scale"], cfg_scale=cs, kappa_g=wc["kappa_g"], tau_ext=tau, seed=0)
    r_v0_te = _eval(v0_te, te_x[:, :, 0], te_meta, te_gt, te_txt, False)
    r_win_te = _eval(win_te, te_x[:, :, 0], te_meta, te_gt, te_txt, clip_z)
    r_win_te["mean_gamma"] = mg_te
    print(f"--- TEST [{key}] (cfg={cs:.1f}, seed=0) ---", flush=True)
    print(f"  [Host  ] ACF={r_v0_te['ACF-MAE']:.4f} FID={r_v0_te['FID']:.3f} Ext={r_v0_te['Ext-Hit']:.3f} Sub={r_v0_te['Sub-Comp']:.3f} dSev={r_v0_te['Delta-Sev']:+.3f} Seg={r_v0_te['Seg-Acc']:.3f} Amp={r_v0_te['Amp-MAE']:.4f} CTTP={r_v0_te['CTTP']:.2f} J={r_v0_te['J-FTSD']:.3f} ACCR={r_v0_te['ACCR-All']:.4f}", flush=True)
    print(f"  [Winner] ACF={r_win_te['ACF-MAE']:.4f} FID={r_win_te['FID']:.3f} Ext={r_win_te['Ext-Hit']:.3f} Sub={r_win_te['Sub-Comp']:.3f} dSev={r_win_te['Delta-Sev']:+.3f} Seg={r_win_te['Seg-Acc']:.3f} Amp={r_win_te['Amp-MAE']:.4f} CTTP={r_win_te['CTTP']:.2f} J={r_win_te['J-FTSD']:.3f} ACCR={r_win_te['ACCR-All']:.4f}", flush=True)
    return {"cfg_scale": cs, "val_records": val_recs, "winner_tag": winner["tag"], "winner_cfg": wc, "test_host": r_v0_te, "test_winner": r_win_te}


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    jobs = [
        ("traffic_18k", ROOT / "data" / "traffic-18k", ROOT / "data" / "traffic-18k" / "qwen_cache", ROOT / "outputs" / "traffic18k_kernels" / "unit_kernels_15x9.npz", False, 1.5, 0.25, True),
        ("hh_power_16k", ROOT / "data" / "hh-power-16k", ROOT / "data" / "hh-power-16k" / "qwen_cache", ROOT / "outputs" / "hh_power_kernels" / "unit_kernels_15x9.npz", False, 1.0, 0.25, True),
        ("precipitation_16k", ROOT / "data" / "trace-precip", ROOT / "data" / "trace-precip" / "qwen_cache_aug", ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz", True, 1.0, 0.35, True),
    ]
    out_json = ROOT / "outputs" / "t2s_real" / "ft_val_tuned_results.json"
    all_res = {}
    for key, ddir, cdir, knpz, is_p, cs, tau, clip_z in jobs:
        all_res[key] = run_domain(key, ddir, cdir, knpz, is_p, cs, tau, clip_z, device)
        out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
