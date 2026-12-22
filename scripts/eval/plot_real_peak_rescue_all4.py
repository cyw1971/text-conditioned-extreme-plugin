"""Generate a 4-panel mechanistic peak-rescue walkthrough for EACH of the 4 real-world
benchmarks (Traffic, Precipitation, HH-Power, Grid-Freq) under VerbalTS + SpecEX (Host-Co-Adapted),
in raw physical units with flat horizontal threshold line(s) theta_ext (+/- theta_ext for Grid-Freq).

Saves to docs/assets/fig_peak_rescue_real_{slug}.pdf and .png.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
for p in ("src", "scripts", "scripts/train", "scripts/eval", "scripts/archive", "scripts/kernels"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_pure_nonmorph_precip import add_ev_regime_to_meta
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import tokenize_text
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_verbalts_host import SynthEXVerbalTS
from train_verbalts_qwen_host import SynthEXVerbalTSQwen
from tune_real_3axis_val import make_stamp_wrapper

OUT_DIR = ROOT / "docs" / "assets"


@torch.no_grad()
def run_one_dataset(cfg: dict, device: torch.device) -> None:
    name = cfg["name"]
    slug = cfg["slug"]
    ddir = cfg["data_dir"]
    info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])

    te_caps = [str(c) for c in np.load(ddir / "test_text_caps.npy", allow_pickle=True)]
    if cfg["is_precip"]:
        tr_meta = add_ev_regime_to_meta(dict(np.load(ddir / "train_meta_gt.npz")))
        te_meta = add_ev_regime_to_meta(dict(np.load(ddir / "test_meta_gt.npz")))
    else:
        tr_meta = add_transport_regime(dict(np.load(ddir / "train_meta_gt.npz")))
        te_meta = add_transport_regime(dict(np.load(ddir / "test_meta_gt.npz")))
    raw_gt = te_meta["raw_ts"].astype(np.float32)

    qc_te = torch.load(ddir / cfg["qcache_te"], map_location="cpu", weights_only=False)
    qf_all, qm_all = qc_te["feats"], qc_te["masks"]

    knpz = np.load(cfg["kern_npz"])
    bs = compute_bin_std(tr_meta["r_gt"], device)
    kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)

    is_qwen = (name != "Precipitation")
    hckpt = torch.load(cfg["v_host"], map_location=device, weights_only=False)
    if is_qwen:
        host = SynthEXVerbalTSQwen(hckpt["diff_cfg"], hckpt["cond_cfg"], qwen_dim=hckpt.get("qwen_dim", 1024)).to(device)
        v_vocab = None
    else:
        host = SynthEXVerbalTS(hckpt["diff_cfg"], hckpt["cond_cfg"], vocab_size=len(hckpt["vocab"])).to(device)
        v_vocab = hckpt["vocab"]
    host.load_state_dict(hckpt["model"])
    host.eval()

    plugin = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"],
        kernels_imag=knpz["kernels_imag"],
        kernel_pol=knpz["polarity"],
        kernel_topo=kt,
        bin_std=bs,
        txt_in_dim=1024,
        d_model=64,
        n_steps=50,
        mode="segment",
        n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(cfg["v_plug"], map_location=device, weights_only=False))
    plugin.eval()

    vc = cfg["v_cfg"]
    plugin.gain_mode = "thresh"
    plugin.tau_ext = vc["tau_ext"]
    plugin.tau_sub = vc["tau_ext"]
    orig_stamp = plugin._stamp_one_kfix
    plugin._stamp_one_kfix = make_stamp_wrapper(plugin, vc["temp_k"], vc["gain_scale"])

    # Run first 256 samples (2 batches of 128) with seed=0
    N = min(256, len(qf_all))
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)
    if not is_qwen:
        ids_all, mask_all, _ = tokenize_text(te_caps[:N], vocab=v_vocab)

    host_finals, spec_finals = [], []
    snaps_all = {20: [], 10: [], 4: [], 0: []}
    tf_all, rlin_all, rproj_all = [], [], []

    torch.manual_seed(0)
    try:
        for i in range(0, N, 128):
            qf = qf_all[i : i + 128].to(device)
            qm = qm_all[i : i + 128].to(device)
            B = qf.shape[0]
            tp = tp_single.unsqueeze(0).expand(B, -1)
            if is_qwen:
                tokens, pad = host.attr_en(qf, qm)
            else:
                ib = torch.from_numpy(ids_all[i : i + 128]).to(device)
                mb = torch.from_numpy(mask_all[i : i + 128]).to(device)
                tokens, pad = host.attr_en(ib, mb)

            x = torch.randn((B, 1, 128), device=device)
            x_host = x.clone()
            E_prev = None
            b_snaps = {}
            b_tf = b_rlin = b_rproj = None

            for step in range(host.generator.num_steps - 1, -1, -1):
                noise = torch.randn_like(x)
                t = torch.full((B,), step, device=device, dtype=torch.long)
                attr_emb = host.cond_projector(tokens, t, pad)

                pn_h, _ = host.generator.predict_noise(x_host, tp, attr_emb, t)
                x_host = ddim.reverse(x_host, pn_h, t, noise, is_determin=False)

                pn, _ = host.generator.predict_noise(x, tp, attr_emb, t)
                x0_hat = ddim.predict_x0(x, pn, t)[:, 0, :]

                if step <= 20:
                    out = plugin(x0_hat, t, qf, qm)
                    ip = out["intent_pred"]
                    smasks = ip["seg_frame_masks"]
                    rp = ip["regime_probs"]
                    is_ext_seg = (rp[:, :, 2] >= vc["tau_ext"]).float() * ip["active_prob"]
                    is_sub_seg = ((rp[:, :, 1] >= vc["tau_ext"]) & (rp[:, :, 2] < vc["tau_ext"])).float() * ip["active_prob"]
                    ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                    sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                    g_b = ip["g_txt_prob"].view(B, 1)
                    lock_mask = torch.maximum(
                        (ext_f >= 0.3).float() * float(step <= vc["t_ext"]),
                        (sub_f >= 0.3).float() * float(step <= vc["t_sub"]),
                    ).unsqueeze(1)
                    M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)

                    S_bg = stft_1d(x0_hat, win)
                    E_cur = out["Y_ev"]
                    E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                    Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                    Y_full = torch.complex(
                        torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                        zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                    )
                    x0_tilde_lin = istft_1d(Y_full, win)
                    delta_lin = x0_tilde_lin - x0_hat
                    if vc["mainlobe"]:
                        pk = delta_lin.gather(1, delta_lin.abs().argmax(dim=1, keepdim=True))
                        sgn = torch.where(pk >= 0, torch.ones_like(pk), -torch.ones_like(pk))
                        delta_proj = sgn * torch.clamp(sgn * delta_lin, min=0.0)
                        x0_tilde = x0_hat + delta_proj
                    else:
                        delta_proj = delta_lin
                        x0_tilde = x0_tilde_lin
                    E_prev = Y_ev

                    if step == max(2, vc["t_ext"]):
                        S_delta = torch.zeros_like(S_bg)
                        S_delta[:, 2:, :] = Y_ev - S_bg[:, 2:, :]
                        b_tf = S_delta.abs().cpu().numpy()
                        b_rlin = (delta_lin * sd).cpu().numpy()
                        b_rproj = (delta_proj * sd).cpu().numpy()

                    if step in snaps_all:
                        b_snaps[step] = x0_tilde.cpu().numpy()

                    if step == 0:
                        x = x0_tilde.unsqueeze(1)
                        continue
                    ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                    omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                    eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                    x = ddim.reverse(x, eff_noise, t, noise, is_determin=False)
                else:
                    x = ddim.reverse(x, pn, t, noise, is_determin=False)

            host_finals.append(x_host[:, 0, :].cpu().numpy())
            spec_finals.append(x[:, 0, :].cpu().numpy())
            for k in snaps_all:
                snaps_all[k].append(b_snaps[k])
            tf_all.append(b_tf)
            rlin_all.append(b_rlin)
            rproj_all.append(b_rproj)
    finally:
        plugin._stamp_one_kfix = orig_stamp

    def to_raw(z_arr):
        raw = np.concatenate(z_arr, axis=0) * sd + mu
        if vc["clip_zero"] and not cfg["is_bipolar"]:
            raw = np.maximum(raw, 0.0)
        return raw

    host_raw = to_raw(host_finals)
    spec_raw = to_raw(spec_finals)
    snaps_raw = {k: to_raw(v) for k, v in snaps_all.items()}
    tf_arr = np.concatenate(tf_all, axis=0)
    rlin_arr = np.concatenate(rlin_all, axis=0)
    rproj_arr = np.concatenate(rproj_all, axis=0)

    ev_valid = te_meta["ev_valid"][:N]
    ev_reg = te_meta.get("ev_regime", None)
    if ev_reg is not None:
        ev_reg = ev_reg[:N]
    ev_center = te_meta["ev_center"][:N]

    # Select best rescued extreme sample (prefer clean single-extreme GT so ALL GT extremes are inside Target Window!)
    best = None
    for i in range(N):
        ext_js = [j for j in range(ev_valid.shape[1]) if ev_valid[i, j] and (ev_reg is None or int(ev_reg[i, j]) == 2)]
        if not ext_js:
            continue
        if name == "Traffic" and len(ext_js) != 1:
            continue
        # Pick the strongest GT extreme event center
        j_best = max(ext_js, key=lambda j: abs(raw_gt[i, int(ev_center[i, j])]))
        c = int(ev_center[i, j_best])
        if not (18 <= c <= 108):
            continue
        lo, hi = max(0, c - 16), min(128, c + 17)
        bg_mask = np.ones(128, dtype=bool)
        bg_mask[max(0, c - 18) : min(128, c + 19)] = False
        if name == "Traffic" and float(np.max(raw_gt[i, bg_mask])) >= thr * 0.98:
            continue
        if cfg["is_bipolar"]:
            h_pk = float(np.max(np.abs(host_raw[i, lo:hi])))
            s_pk = float(np.max(np.abs(spec_raw[i, lo:hi])))
            g_pk = float(np.max(np.abs(raw_gt[i, lo:hi])))
        else:
            h_pk = float(np.max(host_raw[i, lo:hi]))
            s_pk = float(np.max(spec_raw[i, lo:hi]))
            g_pk = float(np.max(raw_gt[i, lo:hi]))

        # Want host below threshold (or weak), SpecEX cleanly above threshold, matching GT
        if not (h_pk < thr and s_pk >= thr * 1.05 and g_pk >= thr):
            continue
        # Want noticeable positive improvement from host to SpecEX
        if (s_pk - h_pk) < 0.15 * thr:
            continue
        bg_diff = float(np.mean(np.abs(spec_raw[i, bg_mask] - host_raw[i, bg_mask]))) / (sd + 1e-6)
        amp_err = abs(s_pk - g_pk) / (thr + 1e-6)
        corr_win = float(np.corrcoef(spec_raw[i, lo:hi], raw_gt[i, lo:hi])[0, 1]) if np.std(spec_raw[i, lo:hi]) > 1e-6 else 0.0
        # For mainlobe datasets, prefer visible positive mainlobe + small clipped sidelobe
        bonus = 0.0
        if vc["mainlobe"]:
            if float(np.max(rproj_arr[i, lo:hi])) > 0.15 * sd and float(np.min(rlin_arr[i, lo:hi])) < -0.03 * sd:
                bonus = 0.8
        score = corr_win * 2.0 - amp_err * 1.2 - bg_diff * 1.5 + min((s_pk - h_pk) / thr, 1.0) * 1.0 + bonus
        if best is None or score > best[0]:
            best = (score, i, c, h_pk, s_pk, g_pk, bg_diff)

    # Relax slightly if no sample had h_pk strictly < thr (e.g. Precipitation)
    if best is None:
        for i in range(N):
            ext_js = [j for j in range(ev_valid.shape[1]) if ev_valid[i, j] and (ev_reg is None or int(ev_reg[i, j]) == 2)]
            if not ext_js:
                continue
            j_best = max(ext_js, key=lambda j: abs(raw_gt[i, int(ev_center[i, j])]))
            c = int(ev_center[i, j_best])
            if not (18 <= c <= 108):
                continue
            lo, hi = max(0, c - 16), min(128, c + 17)
            h_pk = float(np.max(np.abs(host_raw[i, lo:hi])) if cfg["is_bipolar"] else np.max(host_raw[i, lo:hi]))
            s_pk = float(np.max(np.abs(spec_raw[i, lo:hi])) if cfg["is_bipolar"] else np.max(spec_raw[i, lo:hi]))
            g_pk = float(np.max(np.abs(raw_gt[i, lo:hi])) if cfg["is_bipolar"] else np.max(raw_gt[i, lo:hi]))
            if s_pk < thr or s_pk <= h_pk:
                continue
            bg_mask = np.ones(128, dtype=bool)
            bg_mask[max(0, c - 20) : min(128, c + 21)] = False
            bg_diff = float(np.mean(np.abs(spec_raw[i, bg_mask] - host_raw[i, bg_mask]))) / (sd + 1e-6)
            corr_win = float(np.corrcoef(spec_raw[i, lo:hi], raw_gt[i, lo:hi])[0, 1]) if np.std(spec_raw[i, lo:hi]) > 1e-6 else 0.0
            score = corr_win * 2.0 + (s_pk - h_pk) / (thr + 1e-6) - bg_diff
            if best is None or score > best[0]:
                best = (score, i, c, h_pk, s_pk, g_pk, bg_diff)

    assert best is not None, f"No suitable sample found for {name}"
    _, idx, c, h_pk, s_pk, g_pk, bg_diff = best
    print(f"[{name:13s}] idx={idx:3d} center={c:3d} | thr={thr:.4f} | host_pk={h_pk:.4f} -> spec_pk={s_pk:.4f} (GT={g_pk:.4f}) | bg_diff={bg_diff:.3f}", flush=True)

    # Plot 4-panel figure with STRAIGHT HORIZONTAL threshold line(s)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.4,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.35), constrained_layout=True)
    t_axis = np.arange(128)
    win_lo, win_hi = max(0, c - 15), min(127, c + 15)
    unit = cfg["unit"]

    # (a) Mediocre Host Peak vs. GT
    ax = axes[0]
    ax.axvspan(win_lo, win_hi, color="#FFF3CD", alpha=0.55, label="Target Window")
    ax.axhline(thr, color="#C0392B", linestyle="--", linewidth=1.1, label=r"$\theta_{\mathrm{ext}}$" if not cfg["is_bipolar"] else r"$\pm\theta_{\mathrm{ext}}$")
    if cfg["is_bipolar"]:
        ax.axhline(-thr, color="#C0392B", linestyle="--", linewidth=1.1)
    ax.plot(t_axis, raw_gt[idx], color="#7F8C8D", linestyle=":", linewidth=1.1, label="Ground Truth")
    ax.plot(t_axis, host_raw[idx], color="#34495E", linewidth=1.4, label="Frozen Host")
    ax.set_title(f"(a) {name}: Host Output")
    ax.set_xlabel("Time step $t$")
    ax.set_ylabel(unit)
    ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.2)

    # (b) Localized STFT Edit |Delta Y_ev|
    ax = axes[1]
    ax.imshow(tf_arr[idx], aspect="auto", origin="lower", cmap="YlOrRd", extent=[0, 127, 0, 16], interpolation="bilinear")
    ax.axhline(1.5, color="#1F5A8A", linestyle="--", linewidth=1.2)
    ax.text(4, 0.35, r"Host-Governed $f\leq 1$", color="#1F5A8A", fontsize=6.4, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.text(4, 13.5, r"SpecEX $f\geq 2$ Edit", color="#922B21", fontsize=6.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82))
    ax.axvline(win_lo, color="#555555", linestyle=":", linewidth=0.8)
    ax.axvline(win_hi, color="#555555", linestyle=":", linewidth=0.8)
    ax.set_title(r"(b) Localized STFT Edit $|\Delta Y_{\mathrm{ev}}|$")
    ax.set_xlabel("Time step $t$")
    ax.set_ylabel("STFT Freq. Bin $f$")

    # (c) Zoomed Injected Residual (MainLobe P+ or Direct f>=2 Residual)
    ax = axes[2]
    z_lo, z_hi = max(0, c - 18), min(127, c + 19)
    tz = t_axis[z_lo:z_hi]
    r_lin = rlin_arr[idx, z_lo:z_hi]
    r_proj = rproj_arr[idx, z_lo:z_hi]
    ax.axhline(0.0, color="#888888", linewidth=0.8)
    if vc["mainlobe"]:
        clipped = r_lin - r_proj
        ax.fill_between(tz, np.minimum(r_lin, r_proj), np.maximum(r_lin, r_proj), where=(np.abs(clipped) > 1e-6),
                        color="#E74C3C", alpha=0.28, label=r"Clipped $\Delta^-$")
        ax.plot(tz, r_lin, color="#7F8C8D", linestyle="--", linewidth=1.2, label=r"Linear $r_{\mathrm{ev}}$")
        ax.plot(tz, r_proj, color="#1F5A8A", linewidth=1.6, label=r"Projected $\mathcal{P}^+(r_{\mathrm{ev}})$")
        ax.set_title(r"(c) MainLobe $\mathcal{P}^+$ Sidelobe Removal")
    else:
        ax.fill_between(tz, 0.0, r_lin, color="#1F5A8A", alpha=0.18)
        ax.plot(tz, r_lin, color="#1F5A8A", linewidth=1.6, label=r"Injected $r_{\mathrm{ev}}$ ($f\geq 2$)")
        ax.set_title(r"(c) Localized $f\geq 2$ Residual $r_{\mathrm{ev}}$")
    ax.set_xlabel("Time step $t$ (zoomed)")
    ax.set_ylabel(f"Residual ({unit})")
    ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.2)

    # (d) Closed-Loop Peak Emergence (t: 20 -> 10 -> 4 -> 0)
    ax = axes[3]
    ax.axvspan(win_lo, win_hi, color="#FFF3CD", alpha=0.55)
    ax.axhline(thr, color="#C0392B", linestyle="--", linewidth=1.1)
    if cfg["is_bipolar"]:
        ax.axhline(-thr, color="#C0392B", linestyle="--", linewidth=1.1)
    ax.plot(t_axis, raw_gt[idx], color="#7F8C8D", linestyle=":", linewidth=1.1, label="Ground Truth")
    ax.plot(t_axis, snaps_raw[20][idx], color="#A9CCE3", linewidth=0.9, alpha=0.85, label="$t=20$")
    ax.plot(t_axis, snaps_raw[10][idx], color="#5499C7", linewidth=1.1, alpha=0.9, label="$t=10$")
    ax.plot(t_axis, snaps_raw[4][idx], color="#2471A3", linewidth=1.25, label="$t=4$")
    ax.plot(t_axis, spec_raw[idx], color="#D65A31", linewidth=1.6, label="$t=0$ (Final)")
    ax.set_title(r"(d) Closed-Loop Emergence ($t: 20\to 0$)")
    ax.set_xlabel("Time step $t$")
    ax.set_ylabel(unit)
    ax.legend(loc="best", ncol=2, frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.0, columnspacing=0.6)

    pdf_p = OUT_DIR / f"fig_peak_rescue_real_{slug}.pdf"
    png_p = OUT_DIR / f"fig_peak_rescue_real_{slug}.png"
    fig.savefig(pdf_p, bbox_inches="tight", dpi=300)
    fig.savefig(png_p, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  Saved -> {pdf_p}", flush=True)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ds_configs = [
        {
            "name": "Traffic", "slug": "traffic", "unit": "Occupancy",
            "data_dir": ROOT / "data/traffic-18k", "qcache_te": "qwen_cache/test.pt",
            "is_precip": False, "is_bipolar": False,
            "kern_npz": ROOT / "outputs/traffic18k_kernels/unit_kernels_15x9.npz",
            "v_host": ROOT / "outputs/traffic18k_verbalts_host/best.pt",
            "v_plug": ROOT / "outputs/traffic18k_kfix/lsih_kfix.pt",
            "v_cfg": {"tau_ext": 0.25, "t_ext": 2, "t_sub": 1, "sub_scale": 1.0, "temp_k": 1.0, "gain_scale": 1.3, "mainlobe": True, "clip_zero": False},
        },
        {
            "name": "Precipitation", "slug": "precip", "unit": "mm/hr",
            "data_dir": ROOT / "data/trace-precip", "qcache_te": "qwen_cache_pure/test1k.pt",
            "is_precip": True, "is_bipolar": False,
            "kern_npz": ROOT / "outputs/trace_kernels/unit_kernels_15x9.npz",
            "v_host": ROOT / "outputs/trace_verbalts_host/best.pt",
            "v_plug": ROOT / "outputs/real_kernel_fix_v1/precipitation_16k/lsih_kfix.pt",
            "v_cfg": {"tau_ext": 0.35, "t_ext": 2, "t_sub": 1, "sub_scale": 1.0, "temp_k": 1.0, "gain_scale": 1.3, "mainlobe": True, "clip_zero": True},
        },
        {
            "name": "HH-Power", "slug": "hh_power", "unit": "Power (kW)",
            "data_dir": ROOT / "data/hh-power-16k", "qcache_te": "qwen_cache/test.pt",
            "is_precip": False, "is_bipolar": False,
            "kern_npz": ROOT / "outputs/hh_power_kernels/unit_kernels_15x9.npz",
            "v_host": ROOT / "outputs/hh_power_verbalts_host/best.pt",
            "v_plug": ROOT / "outputs/hh_power_kfix/lsih_kfix.pt",
            "v_cfg": {"tau_ext": 0.25, "t_ext": 2, "t_sub": 1, "sub_scale": 1.0, "temp_k": 0.25, "gain_scale": 1.0, "mainlobe": False, "clip_zero": False},
        },
        {
            "name": "Grid-Freq", "slug": "grid_freq", "unit": r"$\Delta f$ (Hz)",
            "data_dir": ROOT / "data/grid-freq-16k", "qcache_te": "qwen_cache/test.pt",
            "is_precip": False, "is_bipolar": True,
            "kern_npz": ROOT / "outputs/gridfreq16k_kernels/unit_kernels_15x9.npz",
            "v_host": ROOT / "outputs/gridfreq16k_verbalts_host/best.pt",
            "v_plug": ROOT / "outputs/gridfreq16k_kfix/lsih_kfix.pt",
            "v_cfg": {"tau_ext": 0.35, "t_ext": 2, "t_sub": 1, "sub_scale": 1.0, "temp_k": 1.0, "gain_scale": 0.6, "mainlobe": False, "clip_zero": False},
        },
    ]
    for cfg in ds_configs[:1]:
        run_one_dataset(cfg, device)


if __name__ == "__main__":
    main()
