"""Deep diagnostic of saved LSIH-Seg3 checkpoints on:
  1) Pure non-morphological Precipitation (priority)
  2) Synth-EX (VerbalTS-Qwen3)

Prints:
  - LSIH intent head confusion matrix ({none, sub, ext} vs GT)
  - LSIH g_txt_prob / active_prob / p_sub / p_ext distributions on GT none/sub/ext segments
  - Generated waveform AttrEvaluator regime confusion matrix ({none, sub, ext} vs GT)
  - Peak amplitude statistics for GT sub vs ext segments (undershoot vs overshoot!)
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

from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator  # noqa: E402
from plugin.lsih import build_lsih_targets  # noqa: E402
from plugin.stft_utils import N_FRAME  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, strip_appended_cues  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin, sample_lsih  # noqa: E402
from train_plugin import compute_bin_std  # noqa: E402
from train_verbalts_host import build_configs  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

CKPT_ROOT = ROOT / "outputs" / "lsih_gain_sharpening"


def print_cm(name: str, gt: np.ndarray, pred: np.ndarray, labels=("none", "sub", "ext")) -> None:
    cm = np.zeros((3, 3), dtype=int)
    for g, p in zip(gt.ravel(), pred.ravel()):
        if 0 <= g < 3 and 0 <= p < 3:
            cm[g, p] += 1
    print(f"\n--- {name} (rows=GT, cols=Pred) ---")
    corner = "GT/Pred"
    header = f"{corner:>8s} " + " ".join(f"{l:>8s}" for l in labels) + "   recall"
    print(header)
    for i, l in enumerate(labels):
        row = cm[i]
        tot = max(row.sum(), 1)
        rec = row[i] / tot
        print(f"{l:>8s} " + " ".join(f"{v:8d}" for v in row) + f"   {rec:.3f}")


@torch.no_grad()
def inspect_lsih_probs(plugin: LSIHExtremePlugin, qf: torch.Tensor, qm: torch.Tensor, meta: dict, n_samples: int, device: torch.device, label: str) -> None:
    plugin.eval()
    g_probs, a_probs, r_probs, r_gts, a_gts, g_gts = [], [], [], [], [], []
    for i in range(0, n_samples, 128):
        fb = qf[i : i + 128].to(device)
        mb = qm[i : i + 128].to(device)
        txt_h = plugin.txt_adapter(fb.float())
        ip = plugin.lsih(txt_h, ~mb)
        idx = np.arange(i, min(i + 128, n_samples))
        tgt = build_lsih_targets(meta, idx, "segment", 3, N_FRAME, device)
        g_probs.append(ip["g_txt_prob"].cpu().numpy())
        a_probs.append(ip["active_prob"].cpu().numpy())
        r_probs.append(ip["regime_probs"].cpu().numpy())
        r_gts.append(tgt["r_gt"].cpu().numpy())
        a_gts.append(tgt["a_gt"].cpu().numpy())
        g_gts.append(tgt["g_gt"].cpu().numpy())

    gp = np.concatenate(g_probs)
    ap = np.concatenate(a_probs)
    rp = np.concatenate(r_probs)
    rg = np.concatenate(r_gts)
    ag = np.concatenate(a_gts)
    gg = np.concatenate(g_gts)
    r_pred = rp.argmax(axis=-1)

    print(f"\n================ {label}: LSIH Probability Diagnostics ================")
    print(f"Sample g_gt mean={gg.mean():.3f} | g_txt_prob mean(gt=0)={gp[gg==0].mean() if (gg==0).any() else -1:.3f}, mean(gt=1)={gp[gg==1].mean():.3f}")
    print(f"Seg a_gt mean={ag.mean():.3f} | active_prob mean(gt=0)={ap[ag==0].mean():.3f}, mean(gt=1)={ap[ag==1].mean():.3f}")
    print(f"active_prob quantiles on gt=1: p10={np.quantile(ap[ag==1],0.1):.3f}, p50={np.quantile(ap[ag==1],0.5):.3f}, p90={np.quantile(ap[ag==1],0.9):.3f}")
    for c, nm in [(0, "none"), (1, "sub"), (2, "ext")]:
        m = rg == c
        if m.any():
            pm = rp[m].mean(axis=0)
            print(f"  GT={nm:4s} (n={m.sum():4d}): mean [p_none, p_sub, p_ext] = [{pm[0]:.3f}, {pm[1]:.3f}, {pm[2]:.3f}]")
    print_cm(f"{label} LSIH regime_head", rg, r_pred)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"

    # ---- Dataset 1: Pure Non-Morphological Precipitation ----
    DATA_P = ROOT / "data" / "trace-precip"
    CACHE_P = DATA_P / "qwen_cache_pure"
    meta_info = json.loads((DATA_P / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])
    te_meta_p = add_ev_regime_to_meta(dict(np.load(DATA_P / "test_meta_gt.npz")))
    tr_meta_p = add_ev_regime_to_meta({k: v[:6000] for k, v in np.load(DATA_P / "train_meta_gt.npz").items()})
    q_te_p = torch.load(CACHE_P / "test1k.pt", map_location="cpu", weights_only=False)
    knpz_p = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    bin_std_p = compute_bin_std(tr_meta_p["r_gt"], device)

    plugin_p = LSIHExtremePlugin(
        kernels_real=knpz_p["kernels_real"], kernels_imag=knpz_p["kernels_imag"], kernel_pol=knpz_p["polarity"],
        bin_std=bin_std_p, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin_p.load_state_dict(torch.load(CKPT_ROOT / "precip_pure" / "lsih_seg3.pt", map_location=device, weights_only=False))
    inspect_lsih_probs(plugin_p, q_te_p["feats"], q_te_p["masks"], te_meta_p, len(te_meta_p["raw_ts"]), device, "Precip-Pure")

    # Also check class imbalance in Precip train targets
    tgt_tr_p = build_lsih_targets(tr_meta_p, np.arange(6000), "segment", 3, N_FRAME, torch.device("cpu"))
    rg_tr = tgt_tr_p["r_gt"].numpy().ravel()
    counts = np.bincount(rg_tr, minlength=3)
    print(f"\nPrecip-Pure train seg class counts [none, sub, ext] = {counts.tolist()} ({(counts/counts.sum()*100).round(1).tolist()}%)")

    # Check peak amplitude distribution in raw_ts for Precip test GT vs V0 vs LSIH (saved gen_v0.npy, gen_lsih.npy)
    gen_v0_path = ROOT / "outputs" / "nonmorph_precip_lsih" / "gen_v0.npy"
    gen_ls_path = ROOT / "outputs" / "nonmorph_precip_lsih" / "gen_lsih.npy"
    if gen_v0_path.is_file() and gen_ls_path.is_file():
        gt_raw = te_meta_p["raw_ts"]
        v0_raw = np.load(gen_v0_path) * sd + mu
        ls_raw = np.load(gen_ls_path) * sd + mu
        gt_max = gt_raw.max(axis=1)
        sub_m = (gt_max > 2.0) & (gt_max < 8.0)
        ext_m = gt_max >= 8.0
        non_m = gt_max <= 2.0
        print("\n--- Precip-Pure Peak Amplitude (mm/hr): mean / median ---")
        for lbl, m in [("none (<=2)", non_m), ("sub (2-8)", sub_m), ("ext (>=8)", ext_m)]:
            print(
                f"  {lbl:10s} (n={m.sum():3d}) | GT={gt_raw[m].max(1).mean():.2f}/{np.median(gt_raw[m].max(1)):.2f} "
                f"| V0={v0_raw[m].max(1).mean():.2f}/{np.median(v0_raw[m].max(1)):.2f} "
                f"| LSIH={ls_raw[m].max(1).mean():.2f}/{np.median(ls_raw[m].max(1)):.2f}"
            )
        # How many sub samples get pushed >= 8.0 (overshoot into ext)?
        print(f"  SUB->EXT overshoot rate (>=8.0): GT={np.mean(gt_raw[sub_m].max(1)>=8):.3f} | V0={np.mean(v0_raw[sub_m].max(1)>=8):.3f} | LSIH={np.mean(ls_raw[sub_m].max(1)>=8):.3f}")
        print(f"  EXT->SUB undershoot rate (<8.0): GT={np.mean(gt_raw[ext_m].max(1)<8):.3f} | V0={np.mean(v0_raw[ext_m].max(1)<8):.3f} | LSIH={np.mean(ls_raw[ext_m].max(1)<8):.3f}")

    # ---- Dataset 2: Synth-EX ----
    DATA_S = ROOT / "data" / "synth-ex"
    te_meta_s = dict(np.load(DATA_S / "test_id_meta_gt.npz"))
    tr_meta_s = dict(np.load(DATA_S / "train_meta_gt.npz"))
    q_te_s = torch.load(DATA_S / "qwen_cache" / "test_id.pt", map_location="cpu", weights_only=False)
    knpz_s = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    bin_std_s = compute_bin_std(tr_meta_s["r_gt"], device)

    plugin_s = LSIHExtremePlugin(
        kernels_real=knpz_s["kernels_real"], kernels_imag=knpz_s["kernels_imag"], kernel_pol=knpz_s["polarity"],
        bin_std=bin_std_s, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin_s.load_state_dict(torch.load(CKPT_ROOT / "synthex" / "lsih_seg3.pt", map_location=device, weights_only=False))
    inspect_lsih_probs(plugin_s, q_te_s["feats"], q_te_s["masks"], te_meta_s, len(q_te_s["feats"]), device, "Synth-EX")


if __name__ == "__main__":
    main()
