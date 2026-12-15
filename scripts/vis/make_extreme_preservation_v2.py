"""Regenerate docs/assets/extreme_preservation.png using current main benchmarks:
  Row 1: Real Traffic-18k (Caltrans PeMS) — V0 vs KernelFix (2_1, T=1.0, tau=0.25, g=1.30)
  Row 2: Synth-EX (VerbalTS-Qwen3)        — V0 vs KernelFix + MainLobe (1 positive peak, 1 negative trough)
All bar-chart metrics come directly from outputs/real_3axis_val_tune/results.json
and outputs/mainlobe_all_splits/results.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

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

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from run_pure_nonmorph_precip import encode_qwen
from run_transport_lsih_unified import add_transport_regime
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen
from tune_real_3axis_val import _ddim_sample_v0, _ddim_sample_with_plugin

ART_DIR = Path(r"C:\Users\Chuya\.gemini\antigravity\brain\e572fcef-55ca-4981-a935-bd0f49e4c51a")


def pick_traffic_cases(gt_raw: np.ndarray, v0_raw: np.ndarray, sp_raw: np.ndarray, thr: float) -> list[int]:
    cands = []
    for i in range(len(gt_raw)):
        g_pk = float(gt_raw[i].max())
        v_pk = float(v0_raw[i].max())
        s_pk = float(sp_raw[i].max())
        if g_pk < thr * 1.2 or s_pk <= v_pk + 0.012:
            continue
        corr_s = float(np.corrcoef(gt_raw[i], sp_raw[i])[0, 1])
        corr_v = float(np.corrcoef(gt_raw[i], v0_raw[i])[0, 1])
        if np.isnan(corr_s) or np.isnan(corr_v) or corr_s < 0.40:
            continue
        cross_bonus = 0.25 if (v_pk < thr and s_pk >= thr) else 0.0
        score = (s_pk - v_pk) / max(g_pk, 1e-3) + 0.8 * corr_s + cross_bonus
        cands.append((score, i))
    cands.sort(key=lambda z: -z[0])
    return [z[1] for z in cands[:2]]


def pick_synthex_cases(gt_x: np.ndarray, v0_x: np.ndarray, ml_x: np.ndarray, meta: dict) -> tuple[int, int]:
    pos_cands, neg_cands = [], []
    base = meta["b_gt"]
    for i in range(len(gt_x)):
        r = gt_x[i] - base[i]
        pk_idx = int(np.argmax(np.abs(r)))
        pol = 1 if r[pk_idx] >= 0 else -1
        corr_m = float(np.corrcoef(gt_x[i], ml_x[i])[0, 1])
        if np.isnan(corr_m) or corr_m < 0.80:
            continue
        # Peak rescue gain relative to V0
        if pol == 1:
            gain = float(ml_x[i, pk_idx] - v0_x[i, pk_idx])
            bg_mae = float(np.mean(np.abs(ml_x[i] - gt_x[i])))
            if gain > 0.6:
                pos_cands.append((corr_m + 0.25 * min(gain, 2.0) - 0.4 * bg_mae, i))
        else:
            gain = float(v0_x[i, pk_idx] - ml_x[i, pk_idx])
            bg_mae = float(np.mean(np.abs(ml_x[i] - gt_x[i])))
            if gain > 0.6:
                neg_cands.append((corr_m + 0.25 * min(gain, 2.0) - 0.4 * bg_mae, i))
    pos_cands.sort(key=lambda z: -z[0])
    neg_cands.sort(key=lambda z: -z[0])
    return pos_cands[0][1], neg_cands[0][1]


def bar_panel(ax, labels, v0_vals, sp_vals, title, v0_lbl, sp_lbl):
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, v0_vals, width=w, color="#94a3b8", label=v0_lbl)
    b2 = ax.bar(x + w / 2, sp_vals, width=w, color="#dc2626", label=sp_lbl)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, min(1.08, max(max(v0_vals), max(sp_vals)) * 1.24))
    ax.set_ylabel("Score", fontsize=9)
    ax.set_title(title, fontsize=10.2, fontweight="bold", color="#0f172a")
    ax.legend(fontsize=7.8, loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # --- Row 1: Traffic-18k ---
    t_dir = ROOT / "data" / "traffic-18k"
    t_info = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
    mu_t, sd_t, thr_t = float(t_info["mu"]), float(t_info["sd"]), float(t_info["raw_threshold"])
    t_te_x = np.load(t_dir / "test_ts.npy").astype(np.float32)[:, :, 0]
    t_te_meta = dict(np.load(t_dir / "test_meta_gt.npz"))
    t_te_raw = t_te_meta["raw_ts"].astype(np.float32)
    t_tr_meta = add_transport_regime(dict(np.load(t_dir / "train_meta_gt.npz")))
    t_te_caps = [str(c) for c in np.load(t_dir / "test_text_caps.npy", allow_pickle=True)]
    qf_te, qm_te = encode_qwen(t_te_caps, t_dir / "qwen_cache" / "test.pt", device, max_len=48)

    ckpt_t = torch.load(ROOT / "outputs" / "traffic18k_verbalts_host" / "best.pt", map_location=device, weights_only=False)
    h_t = SynthEXVerbalTSQwen(ckpt_t["diff_cfg"], ckpt_t["cond_cfg"], qwen_dim=ckpt_t["qwen_dim"]).to(device)
    h_t.load_state_dict(ckpt_t["model"])
    h_t.eval()
    kn_t = np.load(ROOT / "outputs" / "traffic18k_kernels" / "unit_kernels_15x9.npz")
    bs_t = compute_bin_std(t_tr_meta["r_gt"], device)
    kt_t = kn_t["topo"] if "topo" in kn_t else np.ones(len(kn_t["kernels_real"]), dtype=np.int64)
    pl_t = KernelFixLSIHPlugin(
        kernels_real=kn_t["kernels_real"], kernels_imag=kn_t["kernels_imag"], kernel_pol=kn_t["polarity"],
        kernel_topo=kt_t, bin_std=bs_t, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    pl_t.load_state_dict(torch.load(ROOT / "outputs" / "traffic18k_kfix" / "lsih_kfix.pt", map_location=device, weights_only=False))
    pl_t.eval()

    v0_t = _ddim_sample_v0(h_t, qf_te, qm_te, device, is_qwen_host=True, caps=None, vocab=None, is_determin=False, seed=0)
    sp_t = _ddim_sample_with_plugin(
        h_t, pl_t, qf_te, qm_te, device, is_qwen_host=True, caps=None, vocab=None,
        tau_ext=0.25, t_ext=2, t_sub=1, sub_scale=1.0, temp_k=1.0, gain_scale=1.30,
        is_determin=False, seed=0, mainlobe=False,
    )
    v0_t_raw = v0_t * sd_t + mu_t
    sp_t_raw = sp_t * sd_t + mu_t
    ti1, ti2 = pick_traffic_cases(t_te_raw, v0_t_raw, sp_t_raw, thr_t)
    print(f"Selected Traffic-18k cases: #{ti1}, #{ti2}", flush=True)

    t_res = json.loads((ROOT / "outputs" / "real_3axis_val_tune" / "results.json").read_text(encoding="utf-8"))["traffic_18k"]
    tv0, tsp = t_res["test_v0"], t_res["test_balanced"]

    # --- Row 2: Synth-EX (VerbalTS-Qwen3, mainlobe_1.0) ---
    s_dir = ROOT / "data" / "synth-ex"
    s_gt = np.load(s_dir / "test_extreme_ts.npy").astype(np.float32)[:, :, 0]
    s_meta = dict(np.load(s_dir / "test_extreme_meta_gt.npz"))
    s_v0 = np.load(ROOT / "outputs" / "verbalts_qwen_host" / "gen_test_extreme.npy").astype(np.float32)
    s_ml = np.load(ROOT / "outputs" / "mainlobe_all_splits" / "verbalts" / "gen_test_extreme_mainlobe_1.0.npy").astype(np.float32)
    si_pos, si_neg = pick_synthex_cases(s_gt, s_v0, s_ml, s_meta)
    print(f"Selected Synth-EX mainlobe cases: pos=#{si_pos}, neg=#{si_neg}", flush=True)

    s_res = json.loads((ROOT / "outputs" / "mainlobe_all_splits" / "results.json").read_text(encoding="utf-8"))["verbalts"]["test_id"]
    sv0, sml = s_res["V0"], s_res["mainlobe_1.0"]

    # --- Plot ---
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6), facecolor="white")
    t_ax = np.arange(128)

    # Row 1 panels (a), (b)
    for col, (idx, tag) in enumerate([(ti1, "(a)"), (ti2, "(b)")]):
        ax = axes[0, col]
        ax.plot(t_ax, t_te_raw[idx], color="#0f172a", lw=2.0, label="GT (Real)")
        ax.plot(t_ax, v0_t_raw[idx], color="#64748b", lw=1.35, ls="--", label=f"V0 (max={v0_t_raw[idx].max():.3f})")
        ax.plot(t_ax, sp_t_raw[idx], color="#dc2626", lw=1.9, label=f"SpecEX (max={sp_t_raw[idx].max():.3f})")
        ax.axhline(thr_t, color="#0d9488", lw=1.0, ls=":", label=f"Thr={thr_t:.3f}")
        ax.set_title(f"{tag} Real Traffic-18k #{idx}\nGT max={t_te_raw[idx].max():.3f} | Peak rescued", fontsize=10.2, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Time Step", fontsize=9)
        if col == 0:
            ax.set_ylabel("Traffic Occupancy", fontsize=9)
        ax.legend(fontsize=7.6, loc="upper left", frameon=False)
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    bar_panel(
        axes[0, 2],
        ["ExtW ↑", "Seg-Acc ↑", "ACCR-All ↑"],
        [tv0["Ext-Hit"], tv0["Seg-Acc"], tv0["ACCR-All"]],
        [tsp["Ext-Hit"], tsp["Seg-Acc"], tsp["ACCR-All"]],
        "(c) Traffic-18k Preservation\nExtreme & alignment improved",
        "V0 (VerbalTS-Qwen3)",
        "SpecEX (KFix, g=1.30)",
    )

    # Row 2 panels (d), (e)
    for col, (idx, tag, kind) in enumerate([(si_pos, "(d)", "Peak"), (si_neg, "(e)", "Trough")]):
        ax = axes[1, col]
        corr = float(np.corrcoef(s_gt[idx], s_ml[idx])[0, 1])
        ax.plot(t_ax, s_gt[idx], color="#0f172a", lw=2.0, label="GT")
        ax.plot(t_ax, s_v0[idx], color="#64748b", lw=1.35, ls="--", label="V0 (Smoothed)")
        ax.plot(t_ax, s_ml[idx], color="#dc2626", lw=1.9, label="SpecEX (MainLobe)")
        ax.plot(t_ax, s_meta["b_gt"][idx], color="#0d9488", lw=1.0, ls=":", label="Baseline b(t)")
        ax.set_title(f"{tag} Synth-EX {kind} Case #{idx} (r={corr:.2f})\nBackground locked, {kind.lower()} restored", fontsize=10.2, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Time Step", fontsize=9)
        if col == 0:
            ax.set_ylabel("Signal Value", fontsize=9)
        ax.legend(fontsize=7.6, loc="best", frameon=False)
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    bar_panel(
        axes[1, 2],
        ["Ext-Hit ↑", "Sub-Comp ↑", "ACCR-All ↑"],
        [sv0["Extreme-Hit"], sv0["Sub-Compliance"], sv0["ACCR-All"]],
        [sml["Extreme-Hit"], sml["Sub-Compliance"], sml["ACCR-All"]],
        "(f) Synth-EX Regime Preservation (test_id)\nExtreme & sub-comp both improved",
        "V0 (VerbalTS-Qwen3)",
        "SpecEX (MainLobe)",
    )

    fig.suptitle(
        "Extreme-Event Preservation & Background Restraint: Real Traffic-18k & Synth-EX (seed=0)",
        fontsize=13.2, fontweight="bold", color="#0f172a", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_docs = ROOT / "docs" / "assets" / "extreme_preservation.png"
    out_art = ART_DIR / "extreme_preservation_v2.png"
    fig.savefig(out_docs, dpi=200, bbox_inches="tight")
    fig.savefig(out_art, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_docs}\nSaved -> {out_art}", flush=True)


if __name__ == "__main__":
    main()
