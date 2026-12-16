"""Scale-matched lightweight fine-tuning for T2S-Qwen3 on precipitation_16k:
  1) Collect host x0_hat at calibrated cfg_scale=1.0 (instead of cfg=3.0).
  2) Fine-tune lsih_kfix_t2s.pt -> lsih_kfix_t2s_ft.pt (15 epochs, lr=5e-4) with
     extreme-peak supervision so peaks reach thr=2.0 mm/hr.
  3) Evaluate on test (seed=0) with MainLobe + clip>=0 across fixed_0.0, fixed_1.0, and latent_z AWFG.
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
from eval_transport_cttp_accr import TransportAttrEvaluator, frechet_distance, stats
from plugin.lsih import build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_pure_nonmorph_precip import add_ev_regime_to_meta, encode_qwen
from run_t2s_real_all import cache_t2s_endpoints, compute_kernel_topo_loss, pool_qwen, sample_t2s_v0
from synthex.eval_models import SynthEXCTTP, tokenize_text
from test_t2s_precip_latent_awfg import sample_t2s_precip_aligned
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj
from tune_t2s_real_val import compute_window_extrinsic


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT / "data" / "trace-precip"
    save_dir = ROOT / "outputs" / "t2s_real" / "precipitation_16k"
    info = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])

    tr_x = np.load(data_dir / "train_ts.npy").astype(np.float32)
    te_x = np.load(data_dir / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(data_dir / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(data_dir / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_ev_regime_to_meta(dict(np.load(data_dir / "train_meta_gt.npz")))
    te_meta = dict(np.load(data_dir / "test_meta_gt.npz"))
    qf_tr, qm_tr = encode_qwen(tr_caps, data_dir / "qwen_cache_aug" / "train.pt", device, max_len=64)
    qf_te, qm_te = encode_qwen(te_caps, data_dir / "qwen_cache_aug" / "test1k.pt", device, max_len=64)
    emb_tr, emb_te = pool_qwen(qf_tr, qm_tr), pool_qwen(qf_te, qm_te)

    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(save_dir / "lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    ckpt = torch.load(save_dir / "best_dit.pt", map_location=device, weights_only=False)
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(ckpt["model"])
    host.eval()

    knpz = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    bs = compute_bin_std(tr_meta["r_gt"], device)
    kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)
    plug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug.load_state_dict(torch.load(save_dir / "lsih_kfix_t2s.pt", map_location=device, weights_only=False))

    print("1. Collecting cfg=1.0 host x0_hat on train...", flush=True)
    x0_tr, t_tr = cache_t2s_endpoints(host, ae, emb_tr, device, steps=50, cfg_scale=1.0, t_ca=20)

    print("2. Fine-tuning KernelFix plugin on cfg=1.0 distribution (15 epochs)...", flush=True)
    torch.manual_seed(0)
    win = make_hann(device)
    n = len(tr_x)
    idx_all = torch.arange(n, dtype=torch.long)
    tgts = build_lsih_targets(tr_meta, np.arange(n), "segment", 3, 33, torch.device("cpu"))
    b_gt_t = torch.from_numpy(tr_meta["b_gt"].astype(np.float32))
    gt_t = torch.from_numpy(tr_x[:, :, 0].astype(np.float32))
    ds = TensorDataset(
        idx_all, x0_tr, t_tr, gt_t, b_gt_t, qf_tr, qm_tr,
        tgts["g_gt"], tgts["a_gt"], tgts["r_gt"], tgts["p_gt"],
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
            loss_pk = F.smooth_l1_loss(x_rec.amax(dim=1), gb.amax(dim=1))
            l_topo = compute_kernel_topo_loss(out["k_logits"], plug.kernel_topo, tr_meta, idx_np, device)
            loss = loss_spec + 0.5 * loss_wav + 0.3 * loss_pk + 0.5 * l_int + 0.5 * l_topo
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(plug.parameters(), 1.0)
            opt.step()
            ls.append(float(loss.detach()))
        sched.step()
        if ep in (1, 5, 10, 15):
            print(f"  [FT ep {ep:2d}/{epochs}] loss={np.mean(ls):.4f}", flush=True)

    ft_path = save_dir / "lsih_kfix_t2s_ft.pt"
    torch.save(plug.state_dict(), ft_path)
    plug.eval()
    print(f"Saved -> {ft_path}", flush=True)

    # 3. Evaluate on test (seed=0)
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
    tr_gt, te_gt = extract_trace_targets(tr_meta), extract_trace_targets(te_meta)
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
    def _eval(arr: np.ndarray) -> dict:
        raw = np.maximum(arr * sd + mu, 0.0)
        arr = (raw - mu) / sd
        gts = _ets(arr)
        cttp_s = float(np.mean(np.sum(gts * te_txt, axis=1)) * 100.0)
        jftsd = float(frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, te_txt], axis=1))))
        fid = float(frechet_distance(mu_t, cov_t, *stats(gts)))
        ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
        accr = float(0.5 * ((ao["seg_topo_logits"].argmax(-1).cpu().numpy() == te_gt["seg_topo"]).mean() + (ao["seg_reg_logits"].argmax(-1).cpu().numpy() == te_gt["seg_reg"]).mean()))
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x[:, :, 0]))))
        ex = compute_window_extrinsic(arr, te_meta["raw_ts"].astype(np.float32), te_meta, mu, sd, thr)
        return {"ACF-MAE": acf_m, "FID": fid, **ex, "CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr}

    print("\n=== Scale-Matched FT T2S precipitation_16k (test, cfg=1.0, MainLobe+clip>=0) ===", flush=True)
    v0_te = sample_t2s_v0(host, ae, emb_te, device, steps=50, cfg_scale=1.0, seed=0)
    r_v0 = _eval(v0_te)
    print(f"  [Host             ]         | ACF={r_v0['ACF-MAE']:.4f} FID={r_v0['FID']:.3f} Ext={r_v0['Ext-Hit']:.3f} Seg={r_v0['Seg-Acc']:.3f} CTTP={r_v0['CTTP']:.2f} J={r_v0['J-FTSD']:.3f} ACCR={r_v0['ACCR-All']:.4f}", flush=True)
    res = {"Host": r_v0}
    cfgs = [
        ("ft_t12_fixed_0.0_kg1.3", 12, "none", 0.0, 1.0, 1.3),
        ("ft_t12_fixed_0.0_kg1.8", 12, "none", 0.0, 1.0, 1.8),
        ("ft_t20_fixed_1.0_kg1.3", 20, "fixed", 1.0, 1.0, 1.3),
        ("ft_t30_z_l1.0_k200_kg1.3", 30, "latent_z", 1.0, 200.0, 1.3),
        ("ft_t30_z_l1.0_k200_kg1.8", 30, "latent_z", 1.0, 200.0, 1.8),
    ]
    for tag, t_on, gsp, lam, k, kg in cfgs:
        arr, mg = sample_t2s_precip_aligned(host, ae, plug, emb_te, qf_te, qm_te, device, t_on, gsp, lam, k, kappa_g=kg)
        m = _eval(arr)
        m["mean_gamma"] = mg
        res[tag] = m
        print(f"  [{tag:24s}] g={mg:.3f} | ACF={m['ACF-MAE']:.4f} FID={m['FID']:.3f} Ext={m['Ext-Hit']:.3f} Seg={m['Seg-Acc']:.3f} CTTP={m['CTTP']:.2f} J={m['J-FTSD']:.3f} ACCR={m['ACCR-All']:.4f}", flush=True)

    out_p = save_dir / "precip_ft_results.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
