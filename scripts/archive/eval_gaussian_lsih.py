"""3-seed strict same-seed benchmark of Scheme A: Gaussian-LSIH (learnable mu_q, sigma_q)
vs fixed Seg3-LSIH vs V0 under unified single-stage unweighted training + thresh_0.35:
  1) Transportation (morphological real)
  2) Precip-Pure    (pure non-morphological real)

Also prints learned (mu_q, sigma_q) stats to verify queries shift & stretch continuously.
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

from eval_handover_methods import sample_with_handover  # noqa: E402
from eval_joint_lsih import avg_dicts  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats  # noqa: E402
from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME, stft_1d  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, eval_physics, strip_appended_cues  # noqa: E402
from run_transport_lsih_unified import add_transport_regime, eval_transport_physics  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin  # noqa: E402
from train_plugin import build_time_event_mask, cache_host_latents, compute_bin_std  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS, build_configs  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

OUT = ROOT / "outputs" / "gaussian_lsih_eval"
SEEDS = [0, 1, 2]


def train_gaussian(plugin: LSIHExtremePlugin, x0_hats, t_cache, idx_cache, tr_x_flat, tr_meta, qf_tr, qm_tr, device, epochs=20, label=""):
    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    for ep in range(1, epochs + 1):
        plugin.train()
        tot_l, int_l = [], []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "gaussian", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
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
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
            tot_l.append(float(loss.detach())); int_l.append(float(l_int.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[{label}] ep {ep:02d}/{epochs} loss={np.mean(tot_l):.4f} l_intent={np.mean(int_l):.4f}", flush=True)


@torch.no_grad()
def print_gauss_stats(plugin: LSIHExtremePlugin, qf: torch.Tensor, qm: torch.Tensor, device: torch.device, label: str) -> None:
    plugin.eval()
    mus, sigs = [], []
    for i in range(0, len(qf), 256):
        ip = plugin.lsih(plugin.txt_adapter(qf[i : i + 256].to(device).float()), ~qm[i : i + 256].to(device))
        mus.append(ip["mu"].cpu().numpy())
        sigs.append(ip["sigma"].cpu().numpy())
    mu_a = np.concatenate(mus, axis=0)   # (N, 3)
    sig_a = np.concatenate(sigs, axis=0)
    print(f"[{label} Learned Gaussian Queries] (init mu=[0.167, 0.500, 0.833], init sigma=0.167)", flush=True)
    for q in range(mu_a.shape[1]):
        print(f"  slot {q}: mu={mu_a[:,q].mean():.3f}±{mu_a[:,q].std():.3f} (range {mu_a[:,q].min():.3f}..{mu_a[:,q].max():.3f}) | sigma={sig_a[:,q].mean():.3f}±{sig_a[:,q].std():.3f}", flush=True)


def run_transport(device: torch.device) -> dict:
    print("\n================ 1. TRANSPORTATION (3-Seed Same-Seed) ================", flush=True)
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

    plug_seg = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug_seg.load_state_dict(torch.load(ROOT / "outputs" / "transport_lsih_unified" / "lsih_unified.pt", map_location=device, weights_only=False))

    torch.manual_seed(0)
    plug_gau = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="gaussian", n_segments=3,
    ).to(device)
    print(f"Gaussian-LSIH params: {sum(p.numel() for p in plug_gau.parameters() if p.requires_grad):,} (delta=+{sum(p.numel() for p in plug_gau.parameters()) - sum(p.numel() for p in plug_seg.parameters()):,})", flush=True)
    x0_hats, t_cache, idx_cache = cache_host_latents(host, np.transpose(tr_x, (0, 2, 1)), tr_ids, tr_mask, 20, 4, device)
    train_gaussian(plug_gau, x0_hats, t_cache, idx_cache, tr_x[:, :, 0], tr_meta, q_tr["feats"], q_tr["masks"], device, epochs=20, label="Trans-GaussianLSIH")
    print_gauss_stats(plug_gau, q_te["feats"], q_te["masks"], device, "Trans")
    ds_out = OUT / "transportation"
    ds_out.mkdir(parents=True, exist_ok=True)
    torch.save(plug_gau.state_dict(), ds_out / "gaussian_lsih.pt")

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
    def _ets(arr):
        return np.concatenate([cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(arr), 256)], axis=0)

    @torch.no_grad()
    def _etxt(ids, mask):
        return np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)

    ref_ts, ref_txt = _ets(tr_x[:, :, 0]), _etxt(c_ids, c_m)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    te_txt = _etxt(te_c_ids, te_c_m)

    def _eval_arr(arr):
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
        phys = eval_transport_physics(arr, te_x, te_meta_raw["raw_ts"], te_meta_raw, mu, sd)
        return {"CTTP": cttp_s, "J-FTSD": jftsd_s, "ACCR-All": accr, "Ext-Hit": ext_h, "Sub-Comp": sub_c, "FTR": ftr, **phys}

    arms = {
        "V0": None,
        "Seg3_smooth": (plug_seg, "smooth_out"),
        "Seg3_spec_tlock4": (plug_seg, "spec_tlock4"),
        "Gauss_smooth": (plug_gau, "smooth_out"),
        "Gauss_spec_tlock4": (plug_gau, "spec_tlock4"),
    }
    res = {}
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    for name, spec in arms.items():
        ds = []
        for s in SEEDS:
            if spec is None:
                torch.manual_seed(s)
                vs = []
                with torch.no_grad():
                    for i in range(0, len(te_caps), 128):
                        ib = torch.from_numpy(te_ids[i : i + 128]).to(device)
                        mb = torch.from_numpy(te_mask[i : i + 128]).to(device)
                        vs.append(host.sample_ddim((ib.shape[0], 1, 128), tp_single.unsqueeze(0).expand(ib.shape[0], -1), ib, mb)[:, 0, :].cpu().numpy())
                arr = np.concatenate(vs, axis=0)
            else:
                pl, ho = spec
                arr = sample_with_handover(host, pl, q_te["feats"], q_te["masks"], 20, device, handover=ho, host_is_qwen=False, caps=te_caps, vocab=vocab, seed=s)
            ds.append(_eval_arr(arr))
        avg = avg_dicts(ds)
        res[name] = avg
        print(f"  [{name:18s}] CTTP={avg['CTTP']:.2f} J-FTSD={avg['J-FTSD']:.3f} ACCR={avg['ACCR-All']:.4f} Ext-Hit={avg['Ext-Hit']:.4f} Sub-Comp={avg['Sub-Comp']:.4f} FTR={avg['FTR']:.4f} Seg={avg['Seg-Acc']:.4f} Amp={avg['Peak-Amp-MAE']:.4f} POT={avg['POT-Tail-W1']:.4f} ACF={avg['ACF-MAE']:.4f}", flush=True)
    return res


def run_precip(device: torch.device, device_str: str) -> dict:
    print("\n================ 2. PRECIP-PURE (3-Seed Same-Seed) ================", flush=True)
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
    q_tr = torch.load(CACHE / "train6k.pt", map_location="cpu", weights_only=False)
    q_te = torch.load(CACHE / "test1k.pt", map_location="cpu", weights_only=False)

    diff_cfg, cond_cfg = build_configs(device_str)
    host = SynthEXVerbalTSQwen(diff_cfg, cond_cfg, qwen_dim=1024)
    host.load_state_dict(torch.load(ROOT / "outputs" / "lsih_gain_sharpening" / "precip_pure" / "host.pt", map_location=device, weights_only=False))
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    knpz = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    plug_seg = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug_seg.load_state_dict(torch.load(ROOT / "outputs" / "lsih_gain_sharpening" / "precip_pure" / "lsih_seg3.pt", map_location=device, weights_only=False))

    torch.manual_seed(0)
    plug_gau = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="gaussian", n_segments=3,
    ).to(device)
    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), q_tr["feats"], q_tr["masks"], 20, 2, device)
    train_gaussian(plug_gau, x0_hats, t_cache, idx_cache, tr_x[:, :, 0], tr_meta, q_tr["feats"], q_tr["masks"], device, epochs=20, label="Precip-GaussianLSIH")
    print_gauss_stats(plug_gau, q_te["feats"], q_te["masks"], device, "Precip")
    ds_out = OUT / "precip_pure"
    ds_out.mkdir(parents=True, exist_ok=True)
    torch.save(plug_gau.state_dict(), ds_out / "gaussian_lsih.pt")

    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(18):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=256, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt, te_gt = extract_trace_targets(tr_meta_raw), extract_trace_targets(te_meta_raw)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(20):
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
    te_txt = _etxt(te_c_ids, te_c_m)

    def _eval_arr(arr):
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
        phys = eval_physics(arr, te_meta_raw["raw_ts"], te_meta_raw, mu, sd)
        return {"CTTP": cttp_s, "J-FTSD": jftsd_s, "ACCR-All": accr, "Ext-Hit": ext_h, "Sub-Comp": sub_c, "FTR": ftr, "ACF-MAE": acf_m, **phys}

    arms = {
        "V0": None,
        "Seg3_smooth": (plug_seg, "smooth_out"),
        "Seg3_spec_tlock4": (plug_seg, "spec_tlock4"),
        "Gauss_smooth": (plug_gau, "smooth_out"),
        "Gauss_spec_tlock4": (plug_gau, "spec_tlock4"),
    }
    res = {}
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    for name, spec in arms.items():
        ds = []
        for s in SEEDS:
            if spec is None:
                torch.manual_seed(s)
                vs = []
                with torch.no_grad():
                    for i in range(0, len(q_te["feats"]), 128):
                        fb, mb = q_te["feats"][i : i + 128].to(device), q_te["masks"][i : i + 128].to(device)
                        vs.append(host.sample_ddim((fb.shape[0], 1, 128), tp_single.unsqueeze(0).expand(fb.shape[0], -1), fb, mb)[:, 0, :].cpu().numpy())
                arr = np.concatenate(vs, axis=0)
            else:
                pl, ho = spec
                arr = sample_with_handover(host, pl, q_te["feats"], q_te["masks"], 20, device, handover=ho, host_is_qwen=True, seed=s)
            ds.append(_eval_arr(arr))
        avg = avg_dicts(ds)
        res[name] = avg
        print(f"  [{name:18s}] CTTP={avg['CTTP']:.2f} J-FTSD={avg['J-FTSD']:.3f} ACCR={avg['ACCR-All']:.4f} Ext-Hit={avg['Ext-Hit']:.4f} Sub-Comp={avg['Sub-Comp']:.4f} FTR={avg['FTR']:.4f} Seg={avg['Seg-Acc']:.4f} Amp={avg['Peak-Amp-MAE']:.2f} POT={avg['POT-Tail-W1']:.3f} ACF={avg['ACF-MAE']:.4f}", flush=True)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    res = {
        "transportation": run_transport(device),
        "precip_pure": run_precip(device, device_str),
    }
    (OUT / "gaussian_lsih_3seed_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT / 'gaussian_lsih_3seed_results.json'}", flush=True)


if __name__ == "__main__":
    main()
