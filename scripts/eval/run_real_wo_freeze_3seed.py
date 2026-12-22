"""3-seed (seeds=[0, 7, 42]) evaluation of inference-unfrozen (w/o f<=1 Freeze) SpecEX
on all 4 real-world benchmarks (Traffic, Precipitation, HH-Power, Grid-Freq) for VerbalTS.

Compares directly against Full SpecEX (frozen f<=1 shadow trajectory) in outputs/real_3seed_results.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "scripts/train", "scripts/eval", "scripts/archive", "scripts/kernels"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_gridfreq_pipeline import eval_bipolar_metrics
from run_pure_nonmorph_precip import add_ev_regime_to_meta
from run_real_3seed_eval import METRICS, SEEDS, eval_nonneg, train_evaluators
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import tokenize_text
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_verbalts_host import SynthEXVerbalTS
from train_verbalts_qwen_host import SynthEXVerbalTSQwen
from tune_real_3axis_val import make_stamp_wrapper

OUT_JSON = ROOT / "outputs" / "real_wo_freeze_3seed.json"
REF_JSON = ROOT / "outputs" / "real_3seed_results.json"


@torch.no_grad()
def sample_real_wo_freeze(
    host,
    plugin: KernelFixLSIHPlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    device: torch.device,
    is_qwen_host: bool,
    caps: list[str] | None,
    vocab: dict[str, int] | None,
    tau_ext: float,
    t_ext: int,
    t_sub: int,
    sub_scale: float,
    temp_k: float,
    gain_scale: float,
    is_determin: bool,
    t_ca: int = 20,
    seed: int = 0,
    mainlobe: bool = False,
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
    if not is_qwen_host:
        ids_all, mask_all, _ = tokenize_text(caps, vocab=vocab)

    orig_stamp = plugin._stamp_one_kfix
    plugin._stamp_one_kfix = make_stamp_wrapper(plugin, temp_k, gain_scale)
    gens = []
    try:
        for i in range(0, len(qf_all), 128):
            qf = qf_all[i : i + 128].to(device)
            qm = qm_all[i : i + 128].to(device)
            B = qf.shape[0]
            tp = tp_single.unsqueeze(0).expand(B, -1)
            if is_qwen_host:
                tokens, pad = host.attr_en(qf, qm)
            else:
                ib = torch.from_numpy(ids_all[i : i + 128]).to(device)
                mb = torch.from_numpy(mask_all[i : i + 128]).to(device)
                tokens, pad = host.attr_en(ib, mb)

            x = torch.randn((B, 1, 128), device=device)
            E_prev = None
            for step in range(host.generator.num_steps - 1, -1, -1):
                noise = torch.randn_like(x)
                t = torch.full((B,), step, device=device, dtype=torch.long)
                attr_emb = host.cond_projector(tokens, t, pad)
                pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
                x0_hat = ddim.predict_x0(x, pred_noise, t)[:, 0, :]
                if step <= t_ca:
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

                    # Inference-unfrozen: use steered x0_hat instead of frozen shadow x0_bg
                    base_x = x0_hat
                    S_bg = stft_1d(base_x, win)
                    E_cur = out["Y_ev"]
                    E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                    Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                    Y_full = torch.complex(
                        torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                        zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                    )
                    x0_tilde = istft_1d(Y_full, win)
                    if mainlobe:
                        delta = x0_tilde - base_x
                        pk = delta.gather(1, delta.abs().argmax(dim=1, keepdim=True))
                        sgn = torch.where(pk >= 0, torch.ones_like(pk), -torch.ones_like(pk))
                        x0_tilde = base_x + sgn * torch.clamp(sgn * delta, min=0.0)
                    E_prev = Y_ev
                    if step == 0:
                        x = x0_tilde.unsqueeze(1)
                        continue
                    ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                    omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                    eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                    x = ddim.reverse(x, eff_noise, t, noise, is_determin=is_determin)
                else:
                    x = ddim.reverse(x, pred_noise, t, noise, is_determin=is_determin)
            gens.append(x[:, 0, :].cpu().numpy())
    finally:
        plugin._stamp_one_kfix = orig_stamp
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    ref = json.loads(REF_JSON.read_text(encoding="utf-8")) if REF_JSON.is_file() else {}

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

    out_all = {}
    for cfg in ds_configs:
        name = cfg["name"]
        ddir = cfg["data_dir"]
        print(f"\n================ {name} [w/o f<=1 Freeze] (seeds={SEEDS}) ================", flush=True)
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
        per_seed = []
        for s in SEEDS:
            arr = sample_real_wo_freeze(
                vhost, vplug, qf_te, qm_te, device,
                is_qwen_host=is_qwen, caps=None if is_qwen else te_caps, vocab=v_vocab,
                tau_ext=vc["tau_ext"], t_ext=vc["t_ext"], t_sub=vc["t_sub"],
                sub_scale=vc["sub_scale"], temp_k=vc["temp_k"], gain_scale=vc["gain_scale"],
                is_determin=False, t_ca=20, seed=s, mainlobe=vc["mainlobe"],
            )
            r = eval_arr_ds(arr, vc["clip_zero"])
            per_seed.append(r)

        mean_d = {m: float(np.mean([d[m] for d in per_seed])) for m in METRICS}
        std_d = {m: float(np.std([d[m] for d in per_seed], ddof=0)) for m in METRICS}
        out_all[name] = {"per_seed": per_seed, "mean": mean_d, "std": std_d}

        print(
            f"  [wo_f_freeze] CTTP={mean_d['CTTP']:.2f}±{std_d['CTTP']:.2f} | "
            f"J={mean_d['J-FTSD']:.3f}±{std_d['J-FTSD']:.3f} | "
            f"ACCR={mean_d['ACCR-All']:.4f}±{std_d['ACCR-All']:.4f} | "
            f"Ext={mean_d['Ext-Hit']:.3f}±{std_d['Ext-Hit']:.3f} | "
            f"Seg={mean_d['Seg-Acc']:.3f}±{std_d['Seg-Acc']:.3f} | "
            f"Amp={mean_d['Amp-MAE']:.4f}±{std_d['Amp-MAE']:.4f}",
            flush=True,
        )
        if name in ref and "VerbalTS" in ref[name]:
            sp = ref[name]["VerbalTS"]["specex_per_seed"]
            fm = {m: float(np.mean([d[m] for d in sp])) for m in METRICS}
            fs = {m: float(np.std([d[m] for d in sp], ddof=0)) for m in METRICS}
            print(
                f"  [Full SpecEX] CTTP={fm['CTTP']:.2f}±{fs['CTTP']:.2f} | "
                f"J={fm['J-FTSD']:.3f}±{fs['J-FTSD']:.3f} | "
                f"ACCR={fm['ACCR-All']:.4f}±{fs['ACCR-All']:.4f} | "
                f"Ext={fm['Ext-Hit']:.3f}±{fs['Ext-Hit']:.3f} | "
                f"Seg={fm['Seg-Acc']:.3f}±{fs['Seg-Acc']:.3f} | "
                f"Amp={fm['Amp-MAE']:.4f}±{fs['Amp-MAE']:.4f}",
                flush=True,
            )
        OUT_JSON.write_text(json.dumps(out_all, indent=2), encoding="utf-8")

    print("\nSaved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
