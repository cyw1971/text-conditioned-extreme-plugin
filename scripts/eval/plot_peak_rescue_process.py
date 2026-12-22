"""Generate a 4-panel mechanistic visual walkthrough of SpecEX rescuing a single
mediocre/flattened host peak into a crisp extreme event (VerbalTS on SynthExt test-extreme):
  (a) Host Output vs. GT (weak flattened bump below threshold)
  (b) STFT f>=2 Localized Injection |Y_ev - S_ev| (zero below f<=1, localized in LSIH window)
  (c) MainLobe Projection P+ (zoomed event residual: linear r_ev vs. projected P+(r_ev))
  (d) Closed-Loop Denoising Emergence (t=20 -> 10 -> 4 -> 0) vs. GT & threshold

Saves to docs/assets/fig_peak_rescue_process.pdf and .png.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
for p in ("src", "scripts/train", "scripts/eval", "scripts/archive"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen

DATA = ROOT / "data" / "synth-ex"
OUT_PDF = ROOT / "docs" / "assets" / "fig_peak_rescue_process.pdf"
OUT_PNG = ROOT / "docs" / "assets" / "fig_peak_rescue_process.png"


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    te_x = np.squeeze(np.load(DATA / "test_extreme_ts.npy")).astype(np.float32)
    te_meta = dict(np.load(DATA / "test_extreme_meta_gt.npz"))
    qc_te = torch.load(DATA / "qwen_cache" / "test_extreme.pt", map_location="cpu", weights_only=False)
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")

    vckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"]).to(device)
    host.load_state_dict(vckpt["model"])
    host.eval()

    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plugin = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"],
        kernels_imag=knpz["kernels_imag"],
        kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"],
        bin_std=bin_std,
        txt_in_dim=1024,
        d_model=64,
        n_steps=50,
        mode="segment",
        n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(ROOT / "outputs" / "lsih_kernel_fix" / "lsih_kfix.pt", map_location=device, weights_only=False))
    plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = 0.35
    plugin.tau_sub = 0.35

    # Run first 128 samples with seed=0 and record trajectories for both host and SpecEX
    B = 128
    qf = qc_te["feats"][:B].to(device)
    qm = qc_te["masks"][:B].to(device)
    ddim = host.generator.ddim
    tp = torch.arange(128, dtype=torch.float32, device=device).unsqueeze(0).expand(B, -1)
    win = make_hann(device)
    tokens, pad = host.attr_en(qf, qm)

    torch.manual_seed(0)
    x = torch.randn((B, 1, 128), device=device)
    x_host = x.clone()
    E_prev = None

    snap_steps = {20, 10, 4, 0}
    snaps = {}
    saved_tf = None
    saved_r_lin = None
    saved_r_proj = None
    saved_m_spec = None

    for step in range(host.generator.num_steps - 1, -1, -1):
        noise = torch.randn_like(x)
        t = torch.full((B,), step, device=device, dtype=torch.long)
        attr_emb = host.cond_projector(tokens, t, pad)

        # Unedited host trajectory
        pn_h, _ = host.generator.predict_noise(x_host, tp, attr_emb, t)
        x0_h = ddim.predict_x0(x_host, pn_h, t)[:, 0, :]
        x_host = ddim.reverse(x_host, pn_h, t, noise, is_determin=False)

        # Steered SpecEX trajectory (Host-Co-Adapted)
        pn, _ = host.generator.predict_noise(x, tp, attr_emb, t)
        x0_hat = ddim.predict_x0(x, pn, t)[:, 0, :]

        if step <= 20:
            out = plugin(x0_hat, t, qf, qm)
            ip = out["intent_pred"]
            smasks = ip["seg_frame_masks"]
            rp = ip["regime_probs"]
            is_ext_seg = (rp[:, :, 2] >= 0.35).float() * ip["active_prob"]
            is_sub_seg = ((rp[:, :, 1] >= 0.35) & (rp[:, :, 2] < 0.35)).float() * ip["active_prob"]
            ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
            sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
            g_b = ip["g_txt_prob"].view(B, 1)
            lock_mask = torch.maximum(
                (ext_f >= 0.3).float() * float(step <= 4),
                (sub_f >= 0.3).float() * float(step <= 1),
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
            pk = delta_lin.gather(1, delta_lin.abs().argmax(dim=1, keepdim=True))
            sgn = torch.where(pk >= 0, torch.ones_like(pk), -torch.ones_like(pk))
            delta_proj = sgn * torch.clamp(sgn * delta_lin, min=0.0)
            x0_tilde = x0_hat + delta_proj
            E_prev = Y_ev

            if step == 4:
                # Save TF delta map and linear vs projected residual at lock step
                S_delta = torch.zeros_like(S_bg)
                S_delta[:, 2:, :] = Y_ev - S_bg[:, 2:, :]
                saved_tf = S_delta.abs().cpu().numpy()
                saved_r_lin = delta_lin.cpu().numpy()
                saved_r_proj = delta_proj.cpu().numpy()
                saved_m_spec = M_spec[:, 0, :].cpu().numpy()

            if step in snap_steps:
                snaps[step] = x0_tilde.cpu().numpy()

            if step == 0:
                x = x0_tilde.unsqueeze(1)
                continue
            ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
            omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
            eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
            x = ddim.reverse(x, eff_noise, t, noise, is_determin=False)
        else:
            x = ddim.reverse(x, pn, t, noise, is_determin=False)

    host_final = x_host[:, 0, :].cpu().numpy()
    spec_final = x[:, 0, :].cpu().numpy()

    # Find the most photogenic positive extreme sample:
    # - Single positive extreme event in middle/early/late (center in [25, 100])
    # - Host has a visible sub-threshold bump (0.8 <= prom_host < 2.2)
    # - SpecEX rescues cleanly above theta_ext=2.5 and closely matches GT
    # - Noticeable sidelobe suppression (delta_lin has negative part)
    b_gt = te_meta["b_gt"][:B]
    ev_valid = te_meta["ev_valid"][:B]
    ev_center = te_meta["ev_center"][:B]
    ev_pol = te_meta["ev_polarity"][:B]
    ev_topo = te_meta["ev_topology"][:B]
    theta_ext = 2.5

    best = None
    for i in range(B):
        valid_js = [j for j in range(ev_valid.shape[1]) if ev_valid[i, j]]
        if len(valid_js) != 1:
            continue
        j = valid_js[0]
        c = int(ev_center[i, j])
        pol = int(ev_pol[i, j])
        topo = int(ev_topo[i, j])
        if pol != 1 or not (28 <= c <= 98):
            continue
        lo, hi = max(0, c - 16), min(128, c + 17)
        h_prom = float(np.max(host_final[i, lo:hi] - b_gt[i, lo:hi]))
        s_prom = float(np.max(spec_final[i, lo:hi] - b_gt[i, lo:hi]))
        g_prom = float(np.max(te_x[i, lo:hi] - b_gt[i, lo:hi]))
        if not (0.7 <= h_prom <= 2.15 and s_prom >= 2.75 and abs(s_prom - g_prom) < 1.2):
            continue
        # Background preservation & clean host outside window (no false spikes!)
        bg_mask = np.ones(128, dtype=bool)
        bg_mask[max(0, c - 20) : min(128, c + 21)] = False
        bg_diff = float(np.mean(np.abs(spec_final[i, bg_mask] - host_final[i, bg_mask])))
        host_bg_err = float(np.max(np.abs(host_final[i, bg_mask] - te_x[i, bg_mask])))
        if host_bg_err > 1.0:
            continue
        # Ensure positive projection (mainlobe > 0, clipped negative sidelobe < 0)
        if float(np.max(saved_r_proj[i, lo:hi])) < 1.2 or float(np.min(saved_r_proj[i, lo:hi])) < -1e-4:
            continue
        sidelobe = float(-np.min(saved_r_lin[i, lo:hi]))
        if sidelobe < 0.15:
            continue
        corr_win = float(np.corrcoef(spec_final[i, lo:hi], te_x[i, lo:hi])[0, 1])
        score = corr_win * 2.5 - abs(s_prom - g_prom) * 0.6 - bg_diff * 3.0 - host_bg_err * 1.5 + min(sidelobe, 0.8) * 1.0
        if best is None or score > best[0]:
            best = (score, i, c, topo, h_prom, s_prom, g_prom, sidelobe, bg_diff)

    assert best is not None, "No suitable sample found"
    _, idx, c, topo, h_prom, s_prom, g_prom, sidelobe, bg_diff = best
    print(f"Selected sample idx={idx} center={c} topo={topo} | h_prom={h_prom:.2f} s_prom={s_prom:.2f} g_prom={g_prom:.2f} sidelobe={sidelobe:.2f} bg_diff={bg_diff:.3f}")

    # Plot 4-panel mechanistic walkthrough
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.35), constrained_layout=True)
    t_axis = np.arange(128)
    win_lo, win_hi = max(0, c - 15), min(127, c + 15)
    thr_curve = b_gt[idx] + theta_ext

    # (a) Host Mediocre Peak vs. GT
    ax = axes[0]
    ax.axvspan(win_lo, win_hi, color="#FFF3CD", alpha=0.55, label="Target Window")
    ax.plot(t_axis, thr_curve, color="#C0392B", linestyle="--", linewidth=1.0, label=r"$b_{gt}+\theta_{\mathrm{ext}}$")
    ax.plot(t_axis, te_x[idx], color="#7F8C8D", linestyle=":", linewidth=1.1, label="Ground Truth")
    ax.plot(t_axis, host_final[idx], color="#34495E", linewidth=1.4, label="Frozen Host")
    pk_t_h = win_lo + int(np.argmax(host_final[idx, win_lo : win_hi + 1]))
    ax.annotate(
        "Flattened\nsub-threshold",
        xy=(pk_t_h, host_final[idx, pk_t_h]),
        xytext=(max(4, pk_t_h - 46) if pk_t_h > 55 else min(85, pk_t_h + 18), host_final[idx, pk_t_h] + 0.9),
        fontsize=6.5, color="#34495E", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#34495E", lw=0.8),
    )
    ax.set_title("(a) Mediocre Host Peak")
    ax.set_xlabel("Time step $t$")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.2)

    # (b) STFT f>=2 Localized Injection |Delta Y_ev|
    ax = axes[1]
    tf_map = saved_tf[idx]  # (17, 33)
    im = ax.imshow(
        tf_map, aspect="auto", origin="lower", cmap="YlOrRd",
        extent=[0, 127, 0, 16], interpolation="bilinear",
    )
    ax.axhline(1.5, color="#1F5A8A", linestyle="--", linewidth=1.2)
    ax.text(4, 0.35, r"Host-Governed $f\leq 1$ (zero edit)", color="#1F5A8A", fontsize=6.4, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.text(4, 13.5, r"SpecEX $f\geq 2$ Edit", color="#922B21", fontsize=6.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82))
    ax.axvline(win_lo, color="#555555", linestyle=":", linewidth=0.8)
    ax.axvline(win_hi, color="#555555", linestyle=":", linewidth=0.8)
    ax.set_title(r"(b) Localized STFT Edit $|\Delta Y_{\mathrm{ev}}|$")
    ax.set_xlabel("Time step $t$")
    ax.set_ylabel("STFT Freq. Bin $f$")

    # (c) MainLobe P+ Projection (zoomed residual)
    ax = axes[2]
    z_lo, z_hi = max(0, c - 18), min(127, c + 19)
    tz = t_axis[z_lo:z_hi]
    r_lin = saved_r_lin[idx, z_lo:z_hi]
    r_proj = saved_r_proj[idx, z_lo:z_hi]
    ax.axhline(0.0, color="#888888", linewidth=0.8)
    ax.fill_between(tz, np.minimum(r_lin, 0.0), 0.0, color="#E74C3C", alpha=0.28, label=r"Clipped $\Delta^-$")
    ax.plot(tz, r_lin, color="#7F8C8D", linestyle="--", linewidth=1.2, label=r"Linear $r_{\mathrm{ev}}$")
    ax.plot(tz, r_proj, color="#1F5A8A", linewidth=1.6, label=r"Projected $\mathcal{P}^+(r_{\mathrm{ev}})$")
    ax.set_title(r"(c) MainLobe $\mathcal{P}^+$ Sidelobe Removal")
    ax.set_xlabel("Time step $t$ (zoomed)")
    ax.set_ylabel("Injected Residual")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.2)

    # (d) Closed-Loop Denoising Emergence (t=20 -> 10 -> 4 -> 0)
    ax = axes[3]
    ax.axvspan(win_lo, win_hi, color="#FFF3CD", alpha=0.55)
    ax.plot(t_axis, thr_curve, color="#C0392B", linestyle="--", linewidth=1.0)
    ax.plot(t_axis, te_x[idx], color="#7F8C8D", linestyle=":", linewidth=1.1, label="Ground Truth")
    ax.plot(t_axis, snaps[20][idx], color="#A9CCE3", linewidth=0.9, alpha=0.85, label="$t=20$")
    ax.plot(t_axis, snaps[10][idx], color="#5499C7", linewidth=1.1, alpha=0.9, label="$t=10$")
    ax.plot(t_axis, snaps[4][idx], color="#2471A3", linewidth=1.25, label="$t=4$ (lock)")
    ax.plot(t_axis, spec_final[idx], color="#D65A31", linewidth=1.6, label="$t=0$ (Final)")
    ax.set_title(r"(d) Closed-Loop Peak Emergence ($t: 20\to 0$)")
    ax.set_xlabel("Time step $t$")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="best", ncol=2, frameon=True, framealpha=0.9, edgecolor="#DDDDDD", handlelength=1.0, columnspacing=0.6)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=220)
    print("Saved ->", OUT_PDF)


if __name__ == "__main__":
    main()
