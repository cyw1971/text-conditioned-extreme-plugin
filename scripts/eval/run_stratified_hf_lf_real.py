"""Stratified Spectral-Regime Diagnostic across all 4 real-world benchmarks (VerbalTS).

Partitions ground-truth extreme test samples by their event-window high-frequency (f>=2)
energy ratio eta_HF into:
  - HF-Dominated Extremes (eta_HF >= 0.5)
  - LF-Coupled / Broad Extremes (eta_HF < 0.5)
and evaluates Frozen Host vs. SpecEX (Shadow-Locked) vs. SpecEX (Host-Co-Adapted)
on Ext-Hit, Seg-Acc, and Amp-MAE within each stratum.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
for p in ("src", "scripts", "scripts/train", "scripts/eval", "scripts/archive", "scripts/kernels"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from plugin.stft_utils import make_hann, stft_1d, istft_1d
from run_gridfreq_pipeline import sample_v0_qwen
from run_pure_nonmorph_precip import add_ev_regime_to_meta
from run_real_wo_freeze_3seed import sample_real_wo_freeze
from run_transport_lsih_unified import add_transport_regime
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_verbalts_host import SynthEXVerbalTS
from train_verbalts_qwen_host import SynthEXVerbalTSQwen
from tune_real_3axis_val import _ddim_sample_with_plugin

OUT_JSON = ROOT / "outputs" / "real_stratified_hf_lf.json"


def compute_sample_eta_hf(te_x_z: np.ndarray, te_meta: dict, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-sample event-window f>=2 spectral energy ratio eta_HF and extreme mask."""
    win = make_hann(device)
    xt = torch.from_numpy(te_x_z.astype(np.float32)).to(device)
    S = stft_1d(xt, win)  # (N, 17, 33)
    # Remove DC (f=0) or include f=0..1? Use f=0..1 vs f=2..16 energy in event window
    S_bg_e = (S[:, :2, :].abs() ** 2).sum(dim=1).cpu().numpy()   # (N, 33)
    S_ev_e = (S[:, 2:, :].abs() ** 2).sum(dim=1).cpu().numpy()   # (N, 33)

    # Also compute peak height contribution from f>=2: |r_ev(t*)| / (|r_ev(t*)| + |x_bg(t*) - mean(x)|)
    r_ev = istft_1d(torch.complex(
        torch.cat([torch.zeros_like(S[:, :2, :].real), S[:, 2:, :].real], dim=1),
        torch.cat([torch.zeros_like(S[:, :2, :].imag), S[:, 2:, :].imag], dim=1),
    ), win).cpu().numpy()
    x_bg = te_x_z - r_ev

    N = len(te_x_z)
    eta = np.zeros(N, dtype=np.float32)
    is_ext = np.zeros(N, dtype=bool)
    ev_valid = te_meta["ev_valid"]
    ev_reg = te_meta.get("ev_regime", None)
    ev_c = te_meta["ev_center"]
    ev_s = te_meta.get("ev_start", np.clip(ev_c - 8, 0, 127))
    ev_e = te_meta.get("ev_end", np.clip(ev_c + 8, 0, 127))

    for i in range(N):
        # Find extreme events in this sample
        ext_js = []
        for j in range(ev_valid.shape[1]):
            if not ev_valid[i, j]:
                continue
            if ev_reg is None or int(ev_reg[i, j]) == 2:
                ext_js.append(j)
        if not ext_js:
            continue
        is_ext[i] = True
        # Take the strongest extreme event
        ratios = []
        for j in ext_js:
            lo, hi = int(ev_s[i, j]), int(ev_e[i, j])
            lo = max(0, lo); hi = min(127, max(lo + 1, hi))
            seg = te_x_z[i, lo : hi + 1]
            t_star = lo + int(np.argmax(np.abs(seg)))
            hf_amp = abs(float(r_ev[i, t_star]))
            lf_amp = abs(float(x_bg[i, t_star]))
            ratios.append(hf_amp / (hf_amp + lf_amp + 1e-6))
        eta[i] = float(np.mean(ratios))
    return eta, is_ext


def eval_stratum(arr_z: np.ndarray, te_meta: dict, mask: np.ndarray, mu: float, sd: float, thr: float, is_bipolar: bool, do_clip: bool) -> dict:
    if mask.sum() == 0:
        return {"n": 0, "Ext-Hit": float("nan"), "Seg-Acc": float("nan"), "Amp-MAE": float("nan")}
    raw_gen = arr_z[mask] * sd + mu
    if do_clip and not is_bipolar:
        raw_gen = np.maximum(raw_gen, 0.0)
    raw_gt = te_meta["raw_ts"][mask].astype(np.float32)
    ev_valid = te_meta["ev_valid"][mask]
    ev_reg = te_meta.get("ev_regime", None)
    if ev_reg is not None:
        ev_reg = ev_reg[mask]
    ev_c = te_meta["ev_center"][mask]

    hits, seg_ok, amp_errs = [], [], []
    for i in range(len(raw_gen)):
        g = raw_gen[i]
        gt = raw_gt[i]
        if is_bipolar:
            pk_g = float(np.max(np.abs(g)))
            pk_gt = float(np.max(np.abs(gt)))
            t_g = int(np.argmax(np.abs(g)))
        else:
            pk_g = float(np.max(g))
            pk_gt = float(np.max(gt))
            t_g = int(np.argmax(g))
        hits.append(float(pk_g >= thr))
        amp_errs.append(abs(pk_g - pk_gt))

        # Target segment from GT extreme centers
        gt_segs = set()
        for j in range(ev_valid.shape[1]):
            if ev_valid[i, j] and (ev_reg is None or int(ev_reg[i, j]) == 2):
                gt_segs.add(min(2, int(int(ev_c[i, j]) * 3 / 128.0)))
        if gt_segs:
            seg_ok.append(float(min(2, int(t_g * 3 / 128.0)) in gt_segs))

    return {
        "n": int(mask.sum()),
        "Ext-Hit": float(np.mean(hits)),
        "Seg-Acc": float(np.mean(seg_ok)) if seg_ok else float("nan"),
        "Amp-MAE": float(np.mean(amp_errs)),
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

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
        },
    ]

    results = {}
    for cfg in ds_configs:
        name = cfg["name"]
        ddir = cfg["data_dir"]
        info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
        mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
        te_x = np.load(ddir / "test_ts.npy").astype(np.float32)[:, :, 0]
        te_caps = [str(c) for c in np.load(ddir / "test_text_caps.npy", allow_pickle=True)]
        if cfg["is_precip"]:
            tr_meta = add_ev_regime_to_meta(dict(np.load(ddir / "train_meta_gt.npz")))
            te_meta = add_ev_regime_to_meta(dict(np.load(ddir / "test_meta_gt.npz")))
        else:
            tr_meta = add_transport_regime(dict(np.load(ddir / "train_meta_gt.npz")))
            te_meta = add_transport_regime(dict(np.load(ddir / "test_meta_gt.npz")))
        qc_te = torch.load(ddir / cfg["qcache_te"], map_location="cpu", weights_only=False)
        qf_te, qm_te = qc_te["feats"], qc_te["masks"]

        eta, is_ext = compute_sample_eta_hf(te_x, te_meta, device)
        hf_mask = is_ext & (eta >= 0.5)
        lf_mask = is_ext & (eta < 0.5)
        print(f"\n=== {name} | Extreme N={int(is_ext.sum())} | HF-dom (eta>=0.5)={int(hf_mask.sum())} | LF-coupled (eta<0.5)={int(lf_mask.sum())} | mean_eta={eta[is_ext].mean():.3f} ===", flush=True)

        knpz = np.load(cfg["kern_npz"])
        bs = compute_bin_std(tr_meta["r_gt"], device)
        kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)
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

        # Seed 0 quick diagnostic
        h_arr = sample_v0_qwen(vhost, qf_te, qm_te, device, seed=0) if is_qwen else _ddim_sample_with_plugin(
            vhost, vplug, qf_te, qm_te, device,
            is_qwen_host=False, caps=te_caps, vocab=v_vocab,
            tau_ext=vc["tau_ext"], t_ext=vc["t_ext"], t_sub=vc["t_sub"],
            sub_scale=vc["sub_scale"], temp_k=vc["temp_k"], gain_scale=0.0,
            is_determin=False, t_ca=-1, seed=0, mainlobe=False,
        )
        f_arr = _ddim_sample_with_plugin(
            vhost, vplug, qf_te, qm_te, device,
            is_qwen_host=is_qwen, caps=None if is_qwen else te_caps, vocab=v_vocab,
            tau_ext=vc["tau_ext"], t_ext=vc["t_ext"], t_sub=vc["t_sub"],
            sub_scale=vc["sub_scale"], temp_k=vc["temp_k"], gain_scale=vc["gain_scale"],
            is_determin=False, t_ca=20, seed=0, mainlobe=vc["mainlobe"],
        )
        c_arr = sample_real_wo_freeze(
            vhost, vplug, qf_te, qm_te, device,
            is_qwen_host=is_qwen, caps=None if is_qwen else te_caps, vocab=v_vocab,
            tau_ext=vc["tau_ext"], t_ext=vc["t_ext"], t_sub=vc["t_sub"],
            sub_scale=vc["sub_scale"], temp_k=vc["temp_k"], gain_scale=vc["gain_scale"],
            is_determin=False, t_ca=20, seed=0, mainlobe=vc["mainlobe"],
        )

        ds_res = {"mean_eta": float(eta[is_ext].mean())}
        for st_name, msk in (("HF_dom", hf_mask), ("LF_coupled", lf_mask)):
            rh = eval_stratum(h_arr, te_meta, msk, mu, sd, thr, cfg["is_bipolar"], False)
            rf = eval_stratum(f_arr, te_meta, msk, mu, sd, thr, cfg["is_bipolar"], vc["clip_zero"])
            rc = eval_stratum(c_arr, te_meta, msk, mu, sd, thr, cfg["is_bipolar"], vc["clip_zero"])
            ds_res[st_name] = {"Host": rh, "ShadowLocked": rf, "CoAdapted": rc}
            print(f"  [{st_name:10s} n={rh['n']:4d}] Host:   Ext={rh['Ext-Hit']:.3f} Seg={rh['Seg-Acc']:.3f} Amp={rh['Amp-MAE']:.4f}", flush=True)
            print(f"  [{st_name:10s} n={rf['n']:4d}] Locked: Ext={rf['Ext-Hit']:.3f} Seg={rf['Seg-Acc']:.3f} Amp={rf['Amp-MAE']:.4f}", flush=True)
            print(f"  [{st_name:10s} n={rc['n']:4d}] CoAdap: Ext={rc['Ext-Hit']:.3f} Seg={rc['Seg-Acc']:.3f} Amp={rc['Amp-MAE']:.4f}", flush=True)
        results[name] = ds_res

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
