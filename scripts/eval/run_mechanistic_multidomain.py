"""Mechanistic & Extreme-Distribution Verification across SynthExt and all 4 Real-World Benchmarks:
1) Extreme Peak Prominence Distribution (GT vs. Host vs. SIST vs. SpecEX on SynthExt test-extreme):
   W1(peak), KS(peak), pk_mean +/- pk_std, Bg-Err.
2) Multi-Domain Spectral Band Separation (r_{f<=1} vs. Host and E_{f>=2}/GT Host -> +SpecEX)
   across SynthExt, Traffic, Precipitation, HH-Power, and Grid-Freq.
Generates compact figure: docs/assets/fig_app_mechanistic.{png,pdf}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import gaussian_kde, ks_2samp, wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag

CACHE = ROOT / "outputs" / "downstream_tstr" / "gen_cache"
OUT_JSON = ROOT / "outputs" / "interpretability" / "mechanistic_multidomain.json"
ASSETS = ROOT / "docs" / "assets"


@torch.no_grad()
def split_bands(arr: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    win = make_hann(device)
    x = torch.from_numpy(arr.astype(np.float32)).to(device)
    S = stft_1d(x, win)
    S_lo = torch.zeros_like(S); S_lo[:, :2, :] = S[:, :2, :]
    S_hi = torch.zeros_like(S); S_hi[:, 2:, :] = S[:, 2:, :]
    S_lo = torch.complex(S_lo.real, zero_edge_imag(S_lo.imag))
    S_hi = torch.complex(S_hi.real, zero_edge_imag(S_hi.imag))
    return istft_1d(S_lo, win).cpu().numpy(), istft_1d(S_hi, win).cpu().numpy()


def get_ext_stats(arr: np.ndarray, b_gt: np.ndarray, ev_v: np.ndarray, ev_ts: np.ndarray, ev_te: np.ndarray, ev_reg: np.ndarray):
    pks, bg_errs = [], []
    for i in range(len(arr)):
        bg_m = np.ones(128, dtype=bool)
        for j in range(ev_v.shape[1]):
            if not ev_v[i, j]:
                continue
            a, b = max(0, int(ev_ts[i, j])), min(127, int(ev_te[i, j]))
            bg_m[a : b + 1] = False
            if ev_reg[i, j] == 2:
                res = np.abs(arr[i, a : b + 1] - b_gt[i, a : b + 1])
                pks.append(float(res.max()))
        bg_errs.append(float(np.abs(arr[i][bg_m] - b_gt[i][bg_m]).mean()))
    return np.asarray(pks, dtype=np.float32), float(np.mean(bg_errs))


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. SynthExt Extreme-Event Distribution (GT vs Host vs SIST vs SpecEX)
    gt_syn = np.load(ROOT / "data" / "synth-ex" / "test_extreme_ts.npy")[:, :, 0]
    meta_syn = dict(np.load(ROOT / "data" / "synth-ex" / "test_extreme_meta_gt.npz"))
    b_gt = meta_syn["b_gt"]
    ev_v, ev_ts, ev_te, ev_reg = meta_syn["ev_valid"], meta_syn["ev_ts"], meta_syn["ev_te"], meta_syn["ev_regime"]

    gt_pks, gt_bg = get_ext_stats(gt_syn, b_gt, ev_v, ev_ts, ev_te, ev_reg)
    dist_arms = {
        "VerbalTS_Host": ROOT / "outputs" / "verbalts_qwen_host" / "gen_test_extreme.npy",
        "VerbalTS_SIST": ROOT / "outputs" / "sist_vs_ours_verbalts" / "gen_sist_test_extreme.npy",
        "VerbalTS_SpecEX": ROOT / "outputs" / "mainlobe_all_splits" / "verbalts" / "gen_test_extreme_mainlobe_1.0.npy",
        "T2S_Host": ROOT / "outputs" / "t2s_qwen_host" / "gen_test_extreme.npy",
        "T2S_SpecEX": ROOT / "outputs" / "mainlobe_all_splits" / "t2s" / "gen_test_extreme_mainlobe_1.0.npy",
    }
    dist_res = {"GT": {"pk_mean": float(gt_pks.mean()), "pk_std": float(gt_pks.std()), "bg_err": gt_bg}}
    pk_arrays = {"GT": gt_pks}
    for k, p in dist_arms.items():
        a = np.load(p)
        if a.ndim == 3:
            a = a[:, :, 0]
        pks, bg = get_ext_stats(a, b_gt, ev_v, ev_ts, ev_te, ev_reg)
        pk_arrays[k] = pks
        dist_res[k] = {
            "pk_mean": float(pks.mean()),
            "pk_std": float(pks.std()),
            "W1_pk": float(wasserstein_distance(gt_pks, pks)),
            "KS_pk": float(ks_2samp(gt_pks, pks).statistic),
            "bg_err": bg,
        }

    # 2. Multi-Domain Spectral Band Separation across all 5 benchmarks
    domains = [
        ("SynthExt", gt_syn, ROOT / "outputs" / "verbalts_qwen_host" / "gen_test_extreme.npy", ROOT / "outputs" / "mainlobe_all_splits" / "verbalts" / "gen_test_extreme_mainlobe_1.0.npy", ROOT / "outputs" / "t2s_qwen_host" / "gen_test_extreme.npy", ROOT / "outputs" / "mainlobe_all_splits" / "t2s" / "gen_test_extreme_mainlobe_1.0.npy"),
        ("Traffic", np.load(ROOT / "data" / "traffic-18k" / "test_ts.npy")[:, :, 0], ROOT / "outputs" / "traffic18k_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "traffic18k_kfix" / "gen_test_winner.npy", CACHE / "traffic_18k_t2s_host.npy", CACHE / "traffic_18k_t2s_specex.npy"),
        ("Precip.", np.load(ROOT / "data" / "trace-precip" / "test_ts.npy")[:, :, 0], ROOT / "outputs" / "trace_verbalts_host" / "gen_test.npy", CACHE / "precip_verbalts_specex.npy", CACHE / "precipitation_16k_t2s_host.npy", CACHE / "precipitation_16k_t2s_specex.npy"),
        ("HH-Power", np.load(ROOT / "data" / "hh-power-16k" / "test_ts.npy")[:, :, 0], ROOT / "outputs" / "hh_power_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "hh_power_kfix" / "gen_test_winner.npy", CACHE / "hh_power_16k_t2s_host.npy", CACHE / "hh_power_16k_t2s_specex.npy"),
        ("Grid-Freq", np.load(ROOT / "data" / "grid-freq-16k" / "test_ts.npy")[:, :, 0], ROOT / "outputs" / "gridfreq16k_verbalts_host" / "gen_test.npy", ROOT / "outputs" / "gridfreq16k_kfix" / "gen_test_winner.npy", ROOT / "outputs" / "t2s_real" / "grid_freq_16k" / "gen_test_host.npy", ROOT / "outputs" / "t2s_real" / "grid_freq_16k" / "gen_test_specex.npy"),
    ]

    band_multi = {}
    for dname, gt_arr, vh_p, vs_p, th_p, ts_p in domains:
        _, gt_hi = split_bands(gt_arr, device)
        gt_hf_e = float(np.mean(gt_hi ** 2))
        d_out = {}
        for hname, hp, sp in [("VerbalTS", vh_p, vs_p), ("T2S", th_p, ts_p)]:
            ha = np.load(hp); sa = np.load(sp)
            if ha.ndim == 3: ha = ha[:, :, 0]
            if sa.ndim == 3: sa = sa[:, :, 0]
            h_lo, h_hi = split_bands(ha, device)
            s_lo, s_hi = split_bands(sa, device)
            corrs = [float(np.corrcoef(h_lo[i], s_lo[i])[0, 1]) for i in range(len(s_lo)) if np.std(h_lo[i]) > 1e-6 and np.std(s_lo[i]) > 1e-6]
            d_out[hname] = {
                "r_f<=1": float(np.mean(corrs)),
                "p90_f>=2_host_vs_gt": float(np.percentile(np.sqrt((h_hi ** 2).mean(1)), 90) / np.percentile(np.sqrt((gt_hi ** 2).mean(1)), 90)),
                "p90_f>=2_specex_vs_gt": float(np.percentile(np.sqrt((s_hi ** 2).mean(1)), 90) / np.percentile(np.sqrt((gt_hi ** 2).mean(1)), 90)),
            }
        band_multi[dname] = d_out

    summary = {"ext_dist_synthext": dist_res, "band_multi": band_multi}
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # 3. Plot Compact Single-Panel Figure (Multi-Domain f>=2 Tail Amplitude)
    NAVY, BLUE, TEAL, SLATE, CORAL = "#1e3a5f", "#4f7cac", "#2a8c82", "#94a3b8", "#c85a53"
    fig, ax = plt.subplots(1, 1, figsize=(5.6, 3.05), dpi=300)
    fig.patch.set_facecolor("white")

    dnames = list(band_multi.keys())
    x = np.arange(len(dnames))
    w = 0.19
    vh_hf = [band_multi[d]["VerbalTS"]["p90_f>=2_host_vs_gt"] for d in dnames]
    vs_hf = [band_multi[d]["VerbalTS"]["p90_f>=2_specex_vs_gt"] for d in dnames]
    th_hf = [band_multi[d]["T2S"]["p90_f>=2_host_vs_gt"] for d in dnames]
    ts_hf = [band_multi[d]["T2S"]["p90_f>=2_specex_vs_gt"] for d in dnames]

    ax.axhline(1.0, color=CORAL, ls=":", lw=1.1, label="GT Reference (1.0×)")
    ax.bar(x - 1.5 * w, vh_hf, width=w, color=SLATE, label="VerbalTS (Host)")
    ax.bar(x - 0.5 * w, vs_hf, width=w, color=TEAL, label="VerbalTS + SpecEX")
    ax.bar(x + 0.5 * w, th_hf, width=w, color="#cbd5e1", edgecolor=BLUE, lw=0.8, label="T2S (Host)")
    ax.bar(x + 1.5 * w, ts_hf, width=w, color=BLUE, label="T2S + SpecEX")
    ax.set_xticks(x); ax.set_xticklabels(dnames, fontsize=7.8, fontweight="bold", color=NAVY)
    ax.set_ylim(0, 2.02)
    ax.set_ylabel(r"$p_{90}$ Event-Band RMS / GT", fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_title(r"Multi-Domain $f\geq 2$ Event-Band Amplitude Preservation", fontsize=9.2, fontweight="bold", color=NAVY, pad=6)
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(NAVY); ax.spines["bottom"].set_color(NAVY)
    ax.tick_params(axis="y", labelsize=7.6, colors=NAVY)
    ax.legend(fontsize=6.8, loc="upper right", ncol=2, frameon=True, framealpha=0.94, edgecolor="#e2e8f0")

    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.14)
    fig.savefig(ASSETS / "fig_app_mechanistic.png", dpi=300)
    fig.savefig(ASSETS / "fig_app_mechanistic.pdf")
    plt.close(fig)
    print("Saved compact single-panel fig_app_mechanistic PNG + PDF")


if __name__ == "__main__":
    main()
