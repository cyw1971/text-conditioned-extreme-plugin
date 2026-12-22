"""Scale-matched 15-epoch FT + val-only selection (mainlobe=False for bipolar mixed excursions)
for T2S-Qwen3 on Grid-Freq-16k (cfg_scale=1.0, matching Precipitation-16k & HH-POWER-16k).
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
for p in ("src", "scripts", "scripts/train", "scripts/eval", "scripts/archive", "scripts/kernels"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets
from plugin.lsih import build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_gridfreq_pipeline import eval_bipolar_metrics
from run_t2s_real_all import cache_t2s_endpoints, compute_kernel_topo_loss, pool_qwen, sample_t2s_v0
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import SynthEXCTTP, tokenize_text
from test_t2s_precip_latent_awfg import sample_t2s_precip_aligned
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    DATA = ROOT / "data" / "grid-freq-16k"
    SAVE = ROOT / "outputs" / "t2s_real" / "grid_freq_16k"
    info = json.loads((DATA / "meta.json").read_text())
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    va_x = np.load(DATA / "val_ts.npy").astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_transport_regime(dict(np.load(DATA / "train_meta_gt.npz")))
    va_meta, te_meta = dict(np.load(DATA / "val_meta_gt.npz")), dict(np.load(DATA / "test_meta_gt.npz"))

    qc_tr = torch.load(DATA / "qwen_cache" / "train.pt", map_location="cpu", weights_only=False)
    qc_va = torch.load(DATA / "qwen_cache" / "val.pt", map_location="cpu", weights_only=False)
    qc_te = torch.load(DATA / "qwen_cache" / "test.pt", map_location="cpu", weights_only=False)
    qf_tr, qm_tr = qc_tr["feats"], qc_tr["masks"]
    qf_va, qm_va = qc_va["feats"], qc_va["masks"]
    qf_te, qm_te = qc_te["feats"], qc_te["masks"]
    emb_tr, emb_va, emb_te = pool_qwen(qf_tr, qm_tr), pool_qwen(qf_va, qm_va), pool_qwen(qf_te, qm_te)

    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(SAVE / "lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(torch.load(SAVE / "best_dit.pt", map_location=device, weights_only=False)["model"])
    host.eval()

    knpz = np.load(ROOT / "outputs" / "gridfreq16k_kernels" / "unit_kernels_15x9.npz")
    plug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=compute_bin_std(tr_meta["r_gt"], device), txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)

    cs = 1.0
    ft_pt = SAVE / "lsih_kfix_t2s_ft.pt"
    if ft_pt.is_file():
        plug.load_state_dict(torch.load(ft_pt, map_location=device, weights_only=False))
        print("Loaded cached FT:", ft_pt, flush=True)
    else:
        plug.load_state_dict(torch.load(SAVE / "lsih_kfix_t2s.pt", map_location=device, weights_only=False))
        print(f"Caching cfg={cs} host endpoints & FT (15 ep)...", flush=True)
        x0_tr, t_tr = cache_t2s_endpoints(host, ae, emb_tr, device, steps=50, cfg_scale=cs, t_ca=20)
        torch.manual_seed(0)
        win = make_hann(device)
        n = len(tr_x)
        tgts = build_lsih_targets(tr_meta, np.arange(n), "segment", 3, 33, torch.device("cpu"))
        ds = TensorDataset(
            torch.arange(n, dtype=torch.long), x0_tr, t_tr, torch.from_numpy(tr_x[:, :, 0]),
            torch.from_numpy(tr_meta["b_gt"].astype(np.float32)), qf_tr, qm_tr,
            tgts["g_gt"], tgts["a_gt"], tgts["r_gt"], tgts["p_gt"],
        )
        loader = DataLoader(ds, batch_size=128, shuffle=True)
        opt = torch.optim.AdamW(plug.parameters(), lr=5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
        for ep in range(1, 16):
            plug.train(); ls = []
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
                loss_pk = F.smooth_l1_loss(x_rec.abs().amax(dim=1), gb.abs().amax(dim=1))
                l_topo = compute_kernel_topo_loss(out["k_logits"], plug.kernel_topo, tr_meta, idx_np, device)
                loss = loss_spec + 0.5 * loss_wav + 0.3 * loss_pk + 0.5 * l_int + 0.5 * l_topo
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(plug.parameters(), 1.0); opt.step()
                ls.append(float(loss.detach()))
            sched.step()
            if ep in (1, 5, 10, 15):
                print(f"  [FT ep {ep:2d}/15] loss={np.mean(ls):.4f}", flush=True)
        torch.save(plug.state_dict(), ft_pt)
    plug.eval()

    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    va_ids, va_m, _ = tokenize_text(va_caps, vocab=c_v)
    te_ids, te_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(15):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=256, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device)); opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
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

    v0_va = sample_t2s_v0(host, ae, emb_va, device, steps=50, cfg_scale=cs, seed=0)
    r0_va = eval_bipolar_metrics(v0_va, va_x[:, :, 0], va_meta, va_gt, cttp, attr, va_ids, va_m, mu, sd, thr, device)
    print("VAL Host (cfg=1.0):", r0_va, flush=True)

    cands = [
        ("t12_none_kg0.8", 12, "none", 0.0, 1.0, 0.8),
        ("t12_none_kg1.0", 12, "none", 0.0, 1.0, 1.0),
        ("t20_fixed1.0_kg0.8", 20, "fixed", 1.0, 1.0, 0.8),
        ("t20_z_l1.0_kg0.8", 20, "latent_z", 1.0, 200.0, 0.8),
    ]
    best_c, best_s = None, -1e9
    for tag, t_on, gsp, lam, k, kg in cands:
        arr, _ = sample_t2s_precip_aligned(host, ae, plug, emb_va, qf_va, qm_va, device, t_on, gsp, lam, k, cfg_scale=cs, kappa_g=kg, tau_ext=0.25, seed=0, use_mainlobe=False)
        r = eval_bipolar_metrics(arr, va_x[:, :, 0], va_meta, va_gt, cttp, attr, va_ids, va_m, mu, sd, thr, device)
        sc = (r["Ext-Hit"] - r0_va["Ext-Hit"]) + (r["ACCR-All"] - r0_va["ACCR-All"]) + (r["CTTP"] - r0_va["CTTP"]) / 15.0 - (r["J-FTSD"] - r0_va["J-FTSD"])
        print(f"  [VAL {tag:18s}] Ext={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f} sc={sc:+.3f}", flush=True)
        if sc > best_s:
            best_s, best_c = sc, (tag, t_on, gsp, lam, k, kg)

    tag, t_on, gsp, lam, k, kg = best_c
    v0_te = sample_t2s_v0(host, ae, emb_te, device, steps=50, cfg_scale=cs, seed=0)
    sp_te, _ = sample_t2s_precip_aligned(host, ae, plug, emb_te, qf_te, qm_te, device, t_on, gsp, lam, k, cfg_scale=cs, kappa_g=kg, tau_ext=0.25, seed=0, use_mainlobe=False)
    np.save(SAVE / "gen_test_host.npy", v0_te)
    np.save(SAVE / "gen_test_specex.npy", sp_te)
    r_host = eval_bipolar_metrics(v0_te, te_x[:, :, 0], te_meta, te_gt, cttp, attr, te_ids, te_m, mu, sd, thr, device)
    r_spec = eval_bipolar_metrics(sp_te, te_x[:, :, 0], te_meta, te_gt, cttp, attr, te_ids, te_m, mu, sd, thr, device)
    print("\n=== TEST Grid-Freq-16k T2S (FT, mainlobe=False) ===", flush=True)
    print("Host  :", r_host, flush=True)
    print("SpecEX", best_c, ":", r_spec, flush=True)
    (SAVE / "results_ft.json").write_text(json.dumps({"winner": best_c, "test_host": r_host, "test_specex": r_spec}, indent=2))


if __name__ == "__main__":
    main()
