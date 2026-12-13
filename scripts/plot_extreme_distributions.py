"""Plot publication-grade extreme-value preservation distribution figures on E4GEN-Transportation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data" / "e4gen-transport")
    parser.add_argument("--host_dir", type=Path, default=ROOT / "outputs" / "transport_verbalts_host")
    parser.add_argument("--eval_dir", type=Path, default=ROOT / "outputs" / "transport_plugin_v31")
    parser.add_argument("--title", type=str, default="E4GEN-Transportation")
    parser.add_argument("--sev_thr", type=float, default=0.16)
    parser.add_argument("--xmax", type=float, default=0.70)
    args = parser.parse_args()

    DATA = args.data_dir
    OUT_EVAL = args.eval_dir

    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu = float(meta_info["mu"])
    sd = float(meta_info["sd"])
    thr = float(meta_info["raw_threshold"])

    meta_gt = dict(np.load(DATA / "test_meta_gt.npz"))
    gt_raw = meta_gt["raw_ts"]
    caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]

    arms = {
        "GT (Real)": gt_raw,
        "VerbalTS (Host)": np.load(args.host_dir / "gen_test.npy") * sd + mu,
        "V3.1 (t_lock=4)": np.load(OUT_EVAL / "gen_test.npy") * sd + mu,
        "V3.1 (smooth_out)": np.load(OUT_EVAL / "smooth_out" / "gen_test.npy") * sd + mu,
    }
    colors = {
        "GT (Real)": "#111827",
        "VerbalTS (Host)": "#2563eb",
        "V3.1 (t_lock=4)": "#f59e0b",
        "V3.1 (smooth_out)": "#dc2626",
    }
    styles = {
        "GT (Real)": "-",
        "VerbalTS (Host)": "--",
        "V3.1 (t_lock=4)": "-.",
        "V3.1 (smooth_out)": "-",
    }
    lws = {
        "GT (Real)": 2.2,
        "VerbalTS (Host)": 1.6,
        "V3.1 (t_lock=4)": 1.6,
        "V3.1 (smooth_out)": 1.9,
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) Log-scale full marginal tail density
    ax = axes[0, 0]
    grid_a = np.linspace(0.0, args.xmax, 300)
    for name, arr in arms.items():
        vals = np.clip(arr.ravel(), -0.1, args.xmax + 0.05)
        kde = gaussian_kde(vals, bw_method=0.20)
        ax.plot(grid_a, np.maximum(kde(grid_a), 1e-4), label=name, color=colors[name], ls=styles[name], lw=lws[name])
    ax.axvline(thr, color="#10b981", ls=":", lw=1.4, label=f"Thr ({thr})")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 30)
    ax.set_xlim(0.0, args.xmax)
    ax.set_title("(a) Pointwise Tail Density (Log Scale)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Raw Value")
    ax.set_ylabel("Log Density")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # (b) Per-sample maximum distribution
    ax = axes[0, 1]
    grid_b = np.linspace(0.0, args.xmax, 300)
    for name, arr in arms.items():
        smax = np.clip(arr.max(axis=1), 0.0, args.xmax + 0.05)
        kde = gaussian_kde(smax, bw_method=0.22)
        ax.plot(grid_b, kde(grid_b), label=name, color=colors[name], ls=styles[name], lw=lws[name])
    ax.axvline(thr, color="#10b981", ls=":", lw=1.4, label=f"Thr {thr}")
    ax.axvline(args.sev_thr, color="#6366f1", ls=":", lw=1.4, label=f"Severe {args.sev_thr}")
    ax.set_xlim(0.0, args.xmax)
    ax.set_title("(b) Per-Sequence Peak Maximum Distribution", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Sequence Max Value")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # (c) EVT POT Exceedance Survival Function P(X - thr > u | X > thr)
    ax = axes[1, 0]
    u_max = args.xmax * 0.75
    u_grid = np.linspace(0.0, u_max, 200)
    for name, arr in arms.items():
        exc = arr[arr > thr] - thr
        if len(exc) == 0:
            continue
        ccdf = np.array([np.mean(exc > u) for u in u_grid])
        ax.plot(u_grid, np.maximum(ccdf, 1e-4), label=name, color=colors[name], ls=styles[name], lw=lws[name])
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 1.1)
    ax.set_xlim(0.0, u_max)
    ax.set_title("(c) EVT Exceedance Survival Function P(X - thr > u | X > thr)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel(f"Exceedance u = X - {thr}")
    ax.set_ylabel("Survival Probability (Log)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # (d) Conditional Severity Separation (Moderate vs Severe Prompts)
    ax = axes[1, 1]
    low_caps = [c.lower() for c in caps]
    is_sev = np.array([any(w in c for w in ("extreme", "severe", "abruptly large", "threshold-exceeding")) for c in low_caps])
    is_mod = np.array([any(w in c for w in ("moderate", "mild", "normal-range", "sub-threshold")) for c in low_caps])

    arm_names = list(arms.keys())
    x_pos = np.arange(len(arm_names))
    mod_means, mod_sems, sev_means, sev_sems = [], [], [], []
    for name in arm_names:
        smax = arms[name].max(axis=1)
        m_vals = smax[is_mod]
        s_vals = smax[is_sev]
        mod_means.append(float(np.mean(m_vals)))
        mod_sems.append(float(np.std(m_vals) / np.sqrt(len(m_vals))))
        sev_means.append(float(np.mean(s_vals)))
        sev_sems.append(float(np.std(s_vals) / np.sqrt(len(s_vals))))

    w = 0.34
    ax.bar(x_pos - w / 2, mod_means, yerr=mod_sems, width=w, capsize=4, color="#93c5fd", edgecolor="#1d4ed8", label="Moderate Prompt")
    ax.bar(x_pos + w / 2, sev_means, yerr=sev_sems, width=w, capsize=4, color="#fca5a5", edgecolor="#b91c1c", label="Severe/Extreme Prompt")
    for idx in range(len(arm_names)):
        delta = sev_means[idx] - mod_means[idx]
        top = max(sev_means[idx], mod_means[idx]) + max(sev_sems[idx], mod_sems[idx]) + 0.015
        ax.text(idx, top, f"Δ={delta:+.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                color="#b91c1c" if delta < 0 else "#065f46")
    ax.axhline(thr, color="#10b981", ls=":", lw=1.2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(arm_names, fontsize=9)
    max_top = max(
        max(sev_means[i] + sev_sems[i], mod_means[i] + mod_sems[i])
        for i in range(len(arm_names))
    )
    ax.set_ylim(0.0, max_top + 0.12)
    ax.set_title("(d) Text-Conditioned Severity Calibration (Δ_sev)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Mean Sequence Max (±SE)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(f"{args.title}: Extreme-Value Preservation & Tail Distribution Comparison", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png = OUT_EVAL / "extreme_preservation_distributions.png"
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
