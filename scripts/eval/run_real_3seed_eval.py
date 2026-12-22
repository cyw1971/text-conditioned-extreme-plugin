"""Paired 3-seed (seeds=[0, 7, 42]) evaluation on all 4 real-world benchmarks
(Traffic, Precipitation, HH-Power, Grid-Freq) across both VerbalTS and T2S hosts.

Uses the exact saved checkpoints and val-tuned winner configs from Table 2.
Saves per-seed metrics and paired mean +/- std deltas to outputs/real_3seed_results.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "scripts/train", "scripts/eval", "scripts/archive", "scripts/kernels"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_tcep_bench import acf_vec
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats
from run_gridfreq_pipeline import eval_bipolar_metrics, sample_v0_qwen
from run_pure_nonmorph_precip import add_ev_regime_to_meta
from run_t2s_real_all import pool_qwen, sample_t2s_v0
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import SynthEXCTTP, tokenize_text
from test_t2s_precip_latent_awfg import sample_t2s_precip_aligned
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_real_kfix_v1 import compute_window_extrinsic
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj
from train_verbalts_host import SynthEXVerbalTS
from train_verbalts_qwen_host import SynthEXVerbalTSQwen
from tune_real_3axis_val import _ddim_sample_with_plugin

SEEDS = [0, 7, 42]
OUT_JSON = ROOT / "outputs" / "real_3seed_results.json"
METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Ext-Hit", "Seg-Acc", "Amp-MAE")


def train_evaluators(tr_x, tr_caps, te_caps, tr_meta, te_meta, device):
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_ids, te_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(15):
        cttp.train()
        for xb, ib, mb in DataLoader(
            TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(c_ids), torch.from_numpy(c_m)),
            batch_size=256, shuffle=True, drop_last=True,
        ):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt, te_gt = extract_transport_targets(tr_meta), extract_transport_targets(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(18):
        attr.train()
        for xb, tb, rb in DataLoader(
            TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])),
            batch_size=256, shuffle=True,
        ):
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(
                ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1)
            )
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    @torch.no_grad()
    def _ets(arr):
        return np.concatenate(
            [cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy()
             for i in range(0, len(arr), 256)], axis=0
        )

    @torch.no_grad()
    def _etxt(ids, mask):
        return np.concatenate(
            [cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy()
             for i in range(0, len(ids), 256)], axis=0
        )

    ref_ts, ref_txt = _ets(tr_x[:, :, 0]), _etxt(c_ids, c_m)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    te_txt = _etxt(te_ids, te_m)
    return cttp, attr, _ets, mu_j, cov_j, te_txt, te_ids, te_m, te_gt


@torch.no_grad()
def eval_nonneg(arr, te_meta, te_gt, _ets, attr, mu_j, cov_j, te_txt, mu, sd, thr, do_clip, device):
    if do_clip:
        arr = (np.maximum(arr * sd + mu, 0.0) - mu) / sd
    gts = _ets(arr)
    cttp_s = float(np.mean(np.sum(gts * te_txt, axis=1)) * 100.0)
    jftsd = float(frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, te_txt], axis=1))))
    ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
    accr = float(0.5 * (
        (ao["seg_topo_logits"].argmax(-1).cpu().numpy() == te_gt["seg_topo"]).mean()
        + (ao["seg_reg_logits"].argmax(-1).cpu().numpy() == te_gt["seg_reg"]).mean()
    ))
    ex = compute_window_extrinsic(arr, te_meta["raw_ts"].astype(np.float32), te_meta, mu, sd, thr)
    return {"CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr, "Ext-Hit": float(ex["Ext-Hit"]), "Seg-Acc": float(ex["Seg-Acc"]), "Amp-MAE": float(ex["Amp-MAE"])}


def summarize_3seed(host_list: list[dict], spec_list: list[dict]) -> dict:
    out = {"seeds": SEEDS, "host_per_seed": host_list, "specex_per_seed": spec_list, "host_mean": {}, "host_std": {}, "delta_mean": {}, "delta_std": {}}
    for m in METRICS:
        h_vals = np.array([d[m] for d in host_list], dtype=np.float64)
        s_vals = np.array([d[m] for d in spec_list], dtype=np.float64)
        deltas = s_vals - h_vals
        out["host_mean"][m] = float(h_vals.mean())
        out["host_std"][m] = float(h_vals.std(ddof=0))
        out["delta_mean"][m] = float(deltas.mean())
        out["delta_std"][m] = float(deltas.std(ddof=0))
    return out


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    # Dataset specs matching Table 2 exactly
    ds_configs = [
        {
            "name": "Traffic",
            "data_dir": ROOT / "data/traffic-18k",
            "qcache_te": "qwen_cache/test.pt",
            "is_precip": False,
            "is_bipolar": False,
            "kern_npz": ROOT / "outputs/traffic18k_kernels/unit_kernels_15x9.npz",
            "v_host": ROOT / "outputs/traffic18k_verbalts_host/best.pt",
            "v_plug": ROOT / "outputs/traffic18k_kfix/lsih_kfix.pt",
            "v_cfg": {"tau_ext": 0.25, "t_ext": 2, "t_sub": 1, "sub_scale": 1.0, "temp_k": 1.0, "gain_scale": 1.3, "mainlobe": True, "clip_zero": False},
            "t_dir": ROOT / "outputs/t2s_real/traffic_18k",
            "t_cfg": {"cfg_scale": 1.5, "t_on": 12, "gate_space": "none", "lam": 0.0, "k_scale": 1.0, "kappa_g": 1.3, "tau_ext": 0.25, "use_mainlobe": True, "clip_zero": True},
        },
        {
            "name": "Precipitation",
            "data_dir": ROOT / "data/trace-precip",
            "qcache_te": "qwen_cache_pure/test1k.pt",
            "is_precip": True,
            "is_bipolar": False,
            "kern_npz": ROOT / "outputs/trace_kernels/unit_kernels_15x9.npz",
            "v_host": ROOT / "outputs/trace_verbalts_host/best.pt",
            "v_plug": ROOT / "outputs/real_kernel_fix_v1/precipitation_16k/lsih_kfix.pt",
            "v_cfg": {"tau_ext": 0.35, "t_ext": 2, "t_sub": 1, "sub_scale": 1.0, "temp_k": 1.0, "gain_scale": 1.3, "mainlobe": True, "clip_zero": True},
            "t_dir": ROOT / "outputs/t2s_real/precipitation_16k",
            "t_cfg": {"cfg_scale": 1.0, "t_on": 30, "gate_space": "latent_z", "lam": 1.0, "k_scale": 200.0, "kappa_g": 1.3, "tau_ext": 0.35, "use_mainlobe": True, "clip_zero": True},
        },
        {
            "name": "HH-Power",
            "data_dir": ROOT / "data/hh-power-16k",
            "qcache_te": "qwen_cache/test.pt",
            "is_precip": False,
            "is_bipolar": False,
            "kern_npz": ROOT / "outputs/hh_power_kernels/unit_kernels_15x9.npz",
            "v_host": ROOT / "outputs/hh_power_verbalts_host/best.pt",
            "v_plug": ROOT / "outputs/hh_power_kfix/lsih_kfix.pt",
            "v_cfg": {"tau_ext": 0.25, "t_ext": 2, "t_sub": 1, "sub_scale": 1.0, "temp_k": 0.25, "gain_scale": 1.0, "mainlobe": False, "clip_zero": False},
            "t_dir": ROOT / "outputs/t2s_real/hh_power_16k",
            "t_cfg": {"cfg_scale": 1.0, "t_on": 12, "gate_space": "none", "lam": 0.0, "k_scale": 1.0, "kappa_g": 1.3, "tau_ext": 0.25, "use_mainlobe": True, "clip_zero": True},
        },
        {
            "name": "Grid-Freq",
            "data_dir": ROOT / "data/grid-freq-16k",
            "qcache_te": "qwen_cache/test.pt",
            "is_precip": False,
            "is_bipolar": True,
            "kern_npz": ROOT / "outputs/gridfreq16k_kernels/unit_kernels_15x9.npz",
            "v_host": ROOT / "outputs/gridfreq16k_verbalts_host/best.pt",
            "v_plug": ROOT / "outputs/gridfreq16k_kfix/lsih_kfix.pt",
            "v_cfg": {"tau_ext": 0.35, "t_ext": 2, "t_sub": 1, "sub_scale": 1.0, "temp_k": 1.0, "gain_scale": 0.6, "mainlobe": False, "clip_zero": False},
            "t_dir": ROOT / "outputs/t2s_real/grid_freq_16k",
            "t_cfg": {"cfg_scale": 1.0, "t_on": 12, "gate_space": "none", "lam": 0.0, "k_scale": 1.0, "kappa_g": 1.0, "tau_ext": 0.25, "use_mainlobe": False, "clip_zero": False},
        },
    ]

    all_res = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.is_file() else {}
    for cfg in ds_configs:
        name = cfg["name"]
        if name in all_res:
            print(f"\n================ {name} (already cached, skipping) ================", flush=True)
            continue
        ddir = cfg["data_dir"]
        print(f"\n================ {name} (seeds={SEEDS}) ================", flush=True)
        info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
        mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
        tr_x = np.load(ddir / "train_ts.npy").astype(np.float32)
        te_x = np.load(ddir / "test_ts.npy").astype(np.float32)
        tr_caps = [str(c) for c in np.load(ddir / "train_text_caps.npy", allow_pickle=True)]
        te_caps = [str(c) for c in np.load(ddir / "test_text_caps.npy", allow_pickle=True)]
        if cfg["is_precip"]:
            tr_meta = add_ev_regime_to_meta(dict(np.load(ddir / "train_meta_gt.npz")))
        else:
            tr_meta = add_transport_regime(dict(np.load(ddir / "train_meta_gt.npz")))
        te_meta = dict(np.load(ddir / "test_meta_gt.npz"))
        qc_te = torch.load(ddir / cfg["qcache_te"], map_location="cpu", weights_only=False)
        qf_te, qm_te = qc_te["feats"], qc_te["masks"]
        emb_te = pool_qwen(qf_te, qm_te)

        cttp, attr, _ets, mu_j, cov_j, te_txt, te_ids, te_m, te_gt = train_evaluators(
            tr_x, tr_caps, te_caps, tr_meta, te_meta, device
        )

        def eval_arr_ds(arr, do_clip):
            if cfg["is_bipolar"]:
                r = eval_bipolar_metrics(arr, te_x[:, :, 0], te_meta, te_gt, cttp, attr, te_ids, te_m, mu, sd, thr, device)
                return {m: float(r[m]) for m in METRICS}
            return eval_nonneg(arr, te_meta, te_gt, _ets, attr, mu_j, cov_j, te_txt, mu, sd, thr, do_clip, device)

        knpz = np.load(cfg["kern_npz"])
        bs = compute_bin_std(tr_meta["r_gt"], device)
        kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)

        # --- 1. VerbalTS ---
        is_qwen = (name != "Precipitation")
        hckpt = torch.load(cfg["v_host"], map_location=device, weights_only=False)
        if is_qwen:
            vhost = SynthEXVerbalTSQwen(hckpt["diff_cfg"], hckpt["cond_cfg"], qwen_dim=hckpt.get("qwen_dim", 1024)).to(device)
            v_vocab = None
        else:
            vhost = SynthEXVerbalTS(hckpt["diff_cfg"], hckpt["cond_cfg"], vocab_size=len(hckpt["vocab"])).to(device)
            v_vocab = hckpt["vocab"]
        vhost.load_state_dict(hckpt["model"]); vhost.eval()
        vplug = KernelFixLSIHPlugin(
            kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
            kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
        ).to(device)
        vplug.load_state_dict(torch.load(cfg["v_plug"], map_location=device, weights_only=False)); vplug.eval()
        vc = cfg["v_cfg"]
        vh_list, vs_list = [], []
        for s in SEEDS:
            h_arr = sample_v0_qwen(vhost, qf_te, qm_te, device, seed=s) if is_qwen else _ddim_sample_with_plugin(
                vhost, vplug, qf_te, qm_te, device,
                is_qwen_host=False, caps=te_caps, vocab=v_vocab,
                tau_ext=vc["tau_ext"], t_ext=vc["t_ext"], t_sub=vc["t_sub"],
                sub_scale=vc["sub_scale"], temp_k=vc["temp_k"], gain_scale=0.0,
                is_determin=False, t_ca=-1, seed=s, mainlobe=False,
            )
            s_arr = _ddim_sample_with_plugin(
                vhost, vplug, qf_te, qm_te, device,
                is_qwen_host=is_qwen, caps=None if is_qwen else te_caps, vocab=v_vocab,
                tau_ext=vc["tau_ext"], t_ext=vc["t_ext"], t_sub=vc["t_sub"],
                sub_scale=vc["sub_scale"], temp_k=vc["temp_k"], gain_scale=vc["gain_scale"],
                is_determin=False, t_ca=20, seed=s, mainlobe=vc["mainlobe"],
            )
            rh = eval_arr_ds(h_arr, False)
            rs = eval_arr_ds(s_arr, vc["clip_zero"])
            vh_list.append(rh); vs_list.append(rs)
            print(f"  [VerbalTS s={s:2d}] dCTTP={rs['CTTP']-rh['CTTP']:+.2f} dJ={rs['J-FTSD']-rh['J-FTSD']:+.3f} dACCR={(rs['ACCR-All']-rh['ACCR-All'])*100:+.2f}pp dExt={rs['Ext-Hit']-rh['Ext-Hit']:+.3f} dSeg={rs['Seg-Acc']-rh['Seg-Acc']:+.3f} dAmp={rs['Amp-MAE']-rh['Amp-MAE']:+.4f}", flush=True)

        # --- 2. T2S ---
        tdir = cfg["t_dir"]
        tc = cfg["t_cfg"]
        if cfg["name"] == "Grid-Freq":
            # Read exact winner from results_ft.json
            ft_info = json.loads((tdir / "results_ft.json").read_text(encoding="utf-8"))["winner"]
            tc["t_on"], tc["gate_space"], tc["lam"], tc["k_scale"], tc["kappa_g"] = int(ft_info[1]), str(ft_info[2]), float(ft_info[3]), float(ft_info[4]), float(ft_info[5])
        aecfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
        ae = T2SVQVAE(aecfg).to(device)
        ae.load_state_dict(torch.load(tdir / "lavae.pt", map_location=device, weights_only=False)); ae.eval()
        thost = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
        thost.load_state_dict(torch.load(tdir / "best_dit.pt", map_location=device, weights_only=False)["model"]); thost.eval()
        tplug = KernelFixLSIHPlugin(
            kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
            kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
        ).to(device)
        ft_pt = tdir / "lsih_kfix_t2s_ft.pt"
        tplug.load_state_dict(torch.load(ft_pt if ft_pt.is_file() else (tdir / "lsih_kfix_t2s.pt"), map_location=device, weights_only=False)); tplug.eval()
        th_list, ts_list = [], []
        for s in SEEDS:
            h_arr = sample_t2s_v0(thost, ae, emb_te, device, steps=50, cfg_scale=tc["cfg_scale"], seed=s)
            s_arr, _ = sample_t2s_precip_aligned(
                thost, ae, tplug, emb_te, qf_te, qm_te, device,
                tc["t_on"], tc["gate_space"], tc["lam"], tc["k_scale"],
                cfg_scale=tc["cfg_scale"], kappa_g=tc["kappa_g"], tau_ext=tc["tau_ext"],
                seed=s, use_mainlobe=tc["use_mainlobe"],
            )
            rh = eval_arr_ds(h_arr, False)
            rs = eval_arr_ds(s_arr, tc["clip_zero"])
            th_list.append(rh); ts_list.append(rs)
            print(f"  [T2S      s={s:2d}] dCTTP={rs['CTTP']-rh['CTTP']:+.2f} dJ={rs['J-FTSD']-rh['J-FTSD']:+.3f} dACCR={(rs['ACCR-All']-rh['ACCR-All'])*100:+.2f}pp dExt={rs['Ext-Hit']-rh['Ext-Hit']:+.3f} dSeg={rs['Seg-Acc']-rh['Seg-Acc']:+.3f} dAmp={rs['Amp-MAE']-rh['Amp-MAE']:+.4f}", flush=True)

        all_res[name] = {
            "VerbalTS": summarize_3seed(vh_list, vs_list),
            "T2S": summarize_3seed(th_list, ts_list),
        }
        OUT_JSON.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    print("\n=== ALL 4 REAL DATASETS 3-SEED SUMMARY SAVED ->", OUT_JSON, "===", flush=True)


if __name__ == "__main__":
    main()
