"""Evaluate VerbalTS Host vs STFT Extreme Plugin (t_lock=0 / t_lock=4) on E4GEN-Transportation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "e4gen-transport"
OUT_EVAL = ROOT / "outputs" / "transport_plugin_v31"


def acf_vec(x: np.ndarray, max_lag: int = 12) -> np.ndarray:
    """Mean autocorrelation across samples for lags 1..max_lag."""
    xc = x - x.mean(axis=1, keepdims=True)
    var = np.sum(xc ** 2, axis=1) + 1e-8
    acfs = []
    for lag in range(1, max_lag + 1):
        num = np.sum(xc[:, :-lag] * xc[:, lag:], axis=1)
        acfs.append(np.mean(num / var))
    return np.array(acfs, dtype=np.float64)


def eval_arm(gen_norm: np.ndarray, gt_norm: np.ndarray, gt_raw: np.ndarray, meta_gt: dict, mu: float, sd: float, thr: float) -> dict:
    gen_raw = gen_norm * sd + mu
    gt_max = gt_raw.max(axis=1)
    gen_max = gen_raw.max(axis=1)

    is_ext_gt = gt_max > thr
    is_ext_gen = gen_max > thr
    is_sev_gt = gt_max >= 0.16
    is_sev_gen = gen_max >= 0.16

    tp = np.sum(is_ext_gt & is_ext_gen)
    fp = np.sum((~is_ext_gt) & is_ext_gen)
    fn = np.sum(is_ext_gt & (~is_ext_gen))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)

    ext_hit = float(np.mean(is_ext_gen[is_ext_gt])) if np.any(is_ext_gt) else 0.0
    sev_hit = float(np.mean(is_sev_gen[is_sev_gt])) if np.any(is_sev_gt) else 0.0
    far_normal = float(np.mean(is_ext_gen[~is_ext_gt])) if np.any(~is_ext_gt) else 0.0

    # Peak amplitude & localization on annotated event samples
    ev_valid = meta_gt["ev_valid"]
    has_ann = ev_valid.sum(axis=1) > 0
    peak_ratio = float(np.mean(gen_max[has_ann] / np.maximum(gt_max[has_ann], 1e-4)))
    peak_mae = float(np.mean(np.abs(gen_max[has_ann] - gt_max[has_ann])))

    gt_argmax = np.argmax(gt_raw, axis=1)
    gen_argmax = np.argmax(gen_raw, axis=1)
    loc_mae = float(np.mean(np.abs(gen_argmax[has_ann] - gt_argmax[has_ann])))

    # Segment alignment: does gen argmax fall in same [0..42], [42..85], [85..128] segment as GT argmax?
    def to_seg(idx_arr):
        return np.where(idx_arr < 42, 0, np.where(idx_arr < 85, 1, 2))

    seg_acc = float(np.mean(to_seg(gen_argmax[has_ann]) == to_seg(gt_argmax[has_ann])))

    # Distributional tail & ACF fidelity in raw space
    p95_err = float(abs(np.percentile(gen_raw, 95) - np.percentile(gt_raw, 95)))
    p99_err = float(abs(np.percentile(gen_raw, 99) - np.percentile(gt_raw, 99)))
    w1 = float(wasserstein_distance(gt_raw.ravel(), gen_raw.ravel()))
    acf_mae = float(np.mean(np.abs(acf_vec(gen_norm) - acf_vec(gt_norm))))

    return {
        "extreme_hit_097": ext_hit,
        "severe_hit_160": sev_hit,
        "normal_far_097": far_normal,
        "extreme_f1_097": float(f1),
        "peak_ratio": peak_ratio,
        "peak_max_mae": peak_mae,
        "peak_loc_mae": loc_mae,
        "seg_hit_acc": seg_acc,
        "p95_err": p95_err,
        "p99_err": p99_err,
        "marginal_w1": w1,
        "acf_mae": acf_mae,
    }


def plot_cases(gt_raw: np.ndarray, arms_raw: dict[str, np.ndarray], meta_gt: dict, caps: list[str], thr: float, out_png: Path) -> None:
    gt_max = gt_raw.max(axis=1)
    ext_idx = np.argsort(-gt_max)[:3]
    norm_candidates = np.where(gt_max <= thr)[0]
    norm_idx = [int(norm_candidates[0])] if len(norm_candidates) > 0 else [int(np.argmin(gt_max))]
    chosen = list(ext_idx) + norm_idx

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    axes = axes.ravel()
    t = np.arange(gt_raw.shape[1])
    for ax, idx in zip(axes, chosen):
        ax.plot(t, gt_raw[idx], color="#1f2937", lw=1.6, label="GT (E4GEN-Trans)")
        ax.plot(t, arms_raw["VerbalTS"][idx], color="#3b82f6", lw=1.2, alpha=0.85, label="VerbalTS Host")
        ax.plot(t, arms_raw["V3.1 (t_lock=4)"][idx], color="#ef4444", lw=1.4, alpha=0.9, label="VerbalTS + V3.1 (kShape)")
        ax.axhline(thr, color="#10b981", ls="--", lw=1.0, label="Threshold 0.097")
        short_cap = caps[idx][:72] + ("..." if len(caps[idx]) > 72 else "")
        ax.set_title(f"Test #{idx} (GT max={gt_max[idx]:.3f})\n{short_cap}", fontsize=8.5)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("E4GEN-Transportation: VerbalTS vs STFT Extreme Plugin V3.1 (k-Shape)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu = float(meta_info["mu"])
    sd = float(meta_info["sd"])
    thr = float(meta_info["raw_threshold"])

    gt_norm = np.load(DATA / "test_ts.npy")[:, :, 0]
    meta_gt = dict(np.load(DATA / "test_meta_gt.npz"))
    gt_raw = meta_gt["raw_ts"]
    caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]

    arms = {
        "VerbalTS": np.load(ROOT / "outputs" / "transport_verbalts_host" / "gen_test.npy"),
        "V3.1 (t_lock=0)": np.load(OUT_EVAL / "no_lock" / "gen_test.npy"),
        "V3.1 (t_lock=4)": np.load(OUT_EVAL / "gen_test.npy"),
    }
    smooth_path = OUT_EVAL / "smooth_lambda" / "gen_test.npy"
    if smooth_path.exists():
        arms["V3.1 (smooth_lambda)"] = np.load(smooth_path)
    smooth_out_path = OUT_EVAL / "smooth_out" / "gen_test.npy"
    if smooth_out_path.exists():
        arms["V3.1 (smooth_out)"] = np.load(smooth_out_path)

    results = {}
    for name, gen_norm in arms.items():
        results[name] = eval_arm(gen_norm, gt_norm, gt_raw, meta_gt, mu, sd, thr)

    (OUT_EVAL / "e4gen_transport_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    arms_raw = {k: v * sd + mu for k, v in arms.items()}
    plot_cases(gt_raw, arms_raw, meta_gt, caps, thr, OUT_EVAL / "transport_waveforms.png")


if __name__ == "__main__":
    main()
