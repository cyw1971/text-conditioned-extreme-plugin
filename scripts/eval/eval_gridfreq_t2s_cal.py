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
    sys.path.insert(0, str(ROOT / p))

from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets
from run_gridfreq_pipeline import eval_bipolar_metrics
from run_t2s_real_all import pool_qwen, sample_t2s_v0
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import SynthEXCTTP, tokenize_text
from test_t2s_precip_latent_awfg import sample_t2s_precip_aligned
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj


def main() -> None:
    device = torch.device("cuda:0")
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
    qc_va = torch.load(DATA / "qwen_cache" / "val.pt", map_location="cpu", weights_only=False)
    qc_te = torch.load(DATA / "qwen_cache" / "test.pt", map_location="cpu", weights_only=False)
    emb_va = pool_qwen(qc_va["feats"], qc_va["masks"])
    emb_te = pool_qwen(qc_te["feats"], qc_te["masks"])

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
    plug.load_state_dict(torch.load(SAVE / "lsih_kfix_t2s.pt", map_location=device, weights_only=False))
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

    r0 = eval_bipolar_metrics(sample_t2s_v0(host, ae, emb_va, device, steps=50, cfg_scale=1.5, seed=0), va_x[:, :, 0], va_meta, va_gt, cttp, attr, va_ids, va_m, mu, sd, thr, device)
    print("VAL Host:", r0, flush=True)
    best_c, best_s = None, -1e9
    for t_on, gsp, lam, kg in [(6, "none", 0.0, 0.6), (8, "none", 0.0, 0.7), (12, "fixed", 0.5, 0.7), (12, "latent_z", 0.5, 0.7)]:
        arr, _ = sample_t2s_precip_aligned(host, ae, plug, emb_va, qc_va["feats"], qc_va["masks"], device, t_on, gsp, lam, 200.0, cfg_scale=1.5, kappa_g=kg, tau_ext=0.25, seed=0)
        r = eval_bipolar_metrics(arr, va_x[:, :, 0], va_meta, va_gt, cttp, attr, va_ids, va_m, mu, sd, thr, device)
        sc = (r["Ext-Hit"] - r0["Ext-Hit"]) + (r["ACCR-All"] - r0["ACCR-All"]) + (r["CTTP"] - r0["CTTP"]) / 15.0 - (r["J-FTSD"] - r0["J-FTSD"])
        print(f"VAL t={t_on} {gsp} l={lam} kg={kg}: Ext={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} Amp={r['Amp-MAE']:.4f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f} sc={sc:+.3f}", flush=True)
        if sc > best_s:
            best_s, best_c = sc, (t_on, gsp, lam, kg)

    t_on, gsp, lam, kg = best_c
    sp_te, _ = sample_t2s_precip_aligned(host, ae, plug, emb_te, qc_te["feats"], qc_te["masks"], device, t_on, gsp, lam, 200.0, cfg_scale=1.5, kappa_g=kg, tau_ext=0.25, seed=0)
    np.save(SAVE / "gen_test_specex.npy", sp_te)
    r_host = eval_bipolar_metrics(np.load(SAVE / "gen_test_host.npy"), te_x[:, :, 0], te_meta, te_gt, cttp, attr, te_ids, te_m, mu, sd, thr, device)
    r_spec = eval_bipolar_metrics(sp_te, te_x[:, :, 0], te_meta, te_gt, cttp, attr, te_ids, te_m, mu, sd, thr, device)
    print("TEST Host:", r_host, flush=True)
    print("TEST SpecEX", best_c, ":", r_spec, flush=True)
    (SAVE / "results_cal.json").write_text(json.dumps({"winner": best_c, "test_host": r_host, "test_specex": r_spec}, indent=2))


if __name__ == "__main__":
    main()
