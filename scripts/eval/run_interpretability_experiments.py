"""Run Interpretability Quantitative + Visualization Experiments for SpecEX:
1) Per-topology morphological recall & position-diversity check (Synth-EX test_extreme)
2) Spectral band invariance (f <= 1) vs restoration (f >= 2)
3) LSIH intent grounding accuracy (activity, regime, polarity) & 4x4 k-Shape kernel attribution matrix

Saves JSON stats to outputs/interpretability/interp_results.json and
Appendix figure to docs/assets/fig_app_interpretability.{png,pdf}.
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
import torch.nn.functional as F

plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "stixsans"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(ROOT / "src"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from plugin.lsih import build_lsih_targets  # noqa: E402
from plugin.stft_utils import N_FRAME, istft_1d, stft_1d  # noqa: E402
from synthex.eval_models import SynthEXAttributeEvaluator  # noqa: E402
from train_lsih_kernel_fix import KernelFixLSIHPlugin  # noqa: E402
from train_plugin import compute_bin_std  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT = ROOT / "outputs" / "interpretability"
OUT.mkdir(parents=True, exist_ok=True)
ASSETS = ROOT / "docs" / "assets"

TOPO_LABELS = ["Sharp\nImpulse", "Skewed\nSurge", "Double\nPeaks", "Slow-Fall\nDrop"]


def split_bands(arr: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    xt = torch.from_numpy(arr.astype(np.float32)).to(device)
    S = stft_1d(xt)
    S_lo = S.clone(); S_lo[:, 2:, :] = 0
    S_hi = S.clone(); S_hi[:, :2, :] = 0
    lo = istft_1d(S_lo).cpu().numpy()
    hi = istft_1d(S_hi).cpu().numpy()
    return lo, hi


@torch.no_grad()
def eval_per_topo_and_pos(
    arr: np.ndarray,
    gt: np.ndarray,
    meta: dict,
    attr_eval: SynthEXAttributeEvaluator,
    device: torch.device,
) -> dict:
    preds_topo = []
    for i in range(0, len(arr), 256):
        xb = torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)
        out = attr_eval(xb)
        preds_topo.append(out["seg_topo_logits"].argmax(-1).cpu().numpy())
    pred_seg_topo = np.concatenate(preds_topo, axis=0)  # (N, 3)

    # Map classes 1..8 -> 4 topologies (topo = (cls-1)//2 + 1)
    ev_valid = meta["ev_valid"]
    ev_seg = meta["ev_segment"]
    ev_topo = meta["ev_topology"]
    ev_reg = meta["ev_regime"]
    ev_ts = meta["ev_ts"]
    ev_te = meta["ev_te"]
    b_gt = np.squeeze(meta["b_gt"])

    topo_hits = {1: [], 2: [], 3: [], 4: []}
    rel_offsets = []
    for i in range(len(arr)):
        for j in range(ev_valid.shape[1]):
            if not ev_valid[i, j] or int(ev_reg[i, j]) != 2:
                continue
            seg = int(ev_seg[i, j])
            tp = int(ev_topo[i, j])
            p_cls = int(pred_seg_topo[i, seg])
            p_tp = (p_cls - 1) // 2 + 1 if p_cls > 0 else 0
            topo_hits[tp].append(float(p_tp == tp))

            # Peak position dispersion inside segment [seg_s, seg_e]
            ts, te = int(ev_ts[i, j]), int(ev_te[i, j])
            seg_lo = max(0, seg * 42)
            seg_hi = min(127, (seg + 1) * 42)
            pk_pos = seg_lo + int(np.argmax(np.abs(arr[i, seg_lo : seg_hi + 1] - b_gt[i, seg_lo : seg_hi + 1])))
            rel_offsets.append(float(pk_pos - 0.5 * (seg_lo + seg_hi)))

    return {
        "per_topo_recall": {str(k): float(np.mean(v)) for k, v in topo_hits.items()},
        "overall_topo_recall": float(np.mean([x for v in topo_hits.values() for x in v])),
        "pos_std_steps": float(np.std(rel_offsets)),
    }


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    gt_ext = np.squeeze(np.load(DATA / "test_extreme_ts.npy"))
    meta_ext = dict(np.load(DATA / "test_extreme_meta_gt.npz", allow_pickle=True))
    gt_id = np.squeeze(np.load(DATA / "test_id_ts.npy"))
    meta_id = dict(np.load(DATA / "test_id_meta_gt.npz", allow_pickle=True))

    # 1. Per-topology recall, position dispersion, and spectral band stats
    ckpt_eval = torch.load(ROOT / "checkpoints" / "evaluators" / "attr_eval_synthex.pt", map_location=device, weights_only=False)
    attr_eval = SynthEXAttributeEvaluator(hidden=96).to(device)
    attr_eval.load_state_dict(ckpt_eval["model"])
    attr_eval.eval()

    arms = {
        "GT": gt_ext,
        "VerbalTS_Host": np.squeeze(np.load(ROOT / "outputs/verbalts_qwen_host/gen_test_extreme.npy")),
        "VerbalTS_SpecEX": np.squeeze(np.load(ROOT / "outputs/mainlobe_all_splits/verbalts/gen_test_extreme_mainlobe_1.0.npy")),
        "T2S_Host": np.squeeze(np.load(ROOT / "outputs/t2s_qwen_host/gen_test_extreme.npy")),
        "T2S_SpecEX": np.squeeze(np.load(ROOT / "outputs/mainlobe_all_splits/t2s/gen_test_extreme_mainlobe_1.0.npy")),
    }

    gt_lo, gt_hi = split_bands(gt_ext, device)
    e_gt_lo = float(np.mean(np.sum(gt_lo**2, axis=1)))
    e_gt_hi = float(np.mean(np.sum(gt_hi**2, axis=1)))

    topo_results = {}
    band_results = {}
    for name, arr in arms.items():
        topo_results[name] = eval_per_topo_and_pos(arr, gt_ext, meta_ext, attr_eval, device)
        lo, hi = split_bands(arr, device)
        e_lo = float(np.mean(np.sum(lo**2, axis=1)))
        e_hi = float(np.mean(np.sum(hi**2, axis=1)))
        band_results[name] = {
            "f<=1_energy_ratio_vs_gt": e_lo / e_gt_lo,
            "f>=2_energy_ratio_vs_gt": e_hi / e_gt_hi,
        }
        # Paired f<=1 correlation vs Host
        if name.endswith("SpecEX"):
            host_name = name.replace("SpecEX", "Host")
            h_lo, _ = split_bands(arms[host_name], device)
            corrs = [float(np.corrcoef(h_lo[i], lo[i])[0, 1]) for i in range(len(lo))]
            band_results[name]["f<=1_corr_vs_host"] = float(np.mean(corrs))

    # 2. LSIH Intent Grounding Accuracy & 4x4 Kernel Attribution Matrix
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plug_ckpt = torch.load(ROOT / "outputs" / "lsih_kernel_fix" / "lsih_kfix.pt", map_location=device, weights_only=False)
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
    plugin.load_state_dict(plug_ckpt, strict=False)
    plugin.eval()

    lsih_metrics = {}
    attr_mat = np.zeros((4, 4), dtype=np.float64)
    attr_counts = np.zeros(4, dtype=np.int64)

    for split_name, ts_arr, meta_sp in [("test_id", gt_id, meta_id), ("test_extreme", gt_ext, meta_ext)]:
        qc = torch.load(QWEN_CACHE / f"{split_name}.pt", map_location="cpu", weights_only=False)
        q_feats = qc["feats"]
        q_masks = qc["masks"]

        act_preds, act_tgts = [], []
        reg_preds, reg_tgts = [], []
        pol_preds, pol_tgts = [], []

        for i in range(0, len(ts_arr), 128):
            xb = torch.from_numpy(ts_arr[i : i + 128].astype(np.float32)).to(device)
            qf = q_feats[i : i + 128].to(device)
            qm = q_masks[i : i + 128].to(device)
            tb = torch.full((len(xb),), 6, dtype=torch.long, device=device)
            out = plugin(xb, tb, qf, qm)

            idx_np = np.arange(i, i + len(xb))
            tgt = build_lsih_targets(meta_sp, idx_np, "segment", 3, N_FRAME, device)
            ip = out["intent_pred"]

            p_act = (torch.sigmoid(ip["active_logit"]) > 0.35).cpu().numpy()
            t_act = (tgt["a_gt"] > 0.5).cpu().numpy()
            act_preds.append(p_act); act_tgts.append(t_act)

            p_reg = ip["regime_logits"].argmax(-1).cpu().numpy()
            t_reg = tgt["r_gt"].cpu().numpy()
            reg_preds.append(p_reg); reg_tgts.append(t_reg)

            p_pol = (torch.sigmoid(ip["pol_logit"]) > 0.5).cpu().numpy()
            t_pol = (tgt["p_gt"] > 0.5).cpu().numpy()
            pol_preds.append(p_pol); pol_tgts.append(t_pol)

            if split_name == "test_extreme":
                kw = F.softmax(out["k_logits"], dim=-1).cpu().numpy()  # (B, 3, K)
                k_topo = plugin.kernel_topo.cpu().numpy()  # (K,) in 1..4
                if "sub_attr" not in locals():
                    sub_attr = np.zeros((4, kw.shape[-1]), dtype=np.float64)
                for bi in range(len(xb)):
                    gi = i + bi
                    for j in range(meta_sp["ev_valid"].shape[1]):
                        if meta_sp["ev_valid"][gi, j]:
                            seg = int(meta_sp["ev_segment"][gi, j])
                            gt_tp = int(meta_sp["ev_topology"][gi, j])
                            if 1 <= gt_tp <= 4:
                                w_vec = kw[bi, seg]
                                sub_attr[gt_tp - 1] += w_vec
                                for kt in range(1, 5):
                                    attr_mat[gt_tp - 1, kt - 1] += float(w_vec[k_topo == kt].sum())
                                attr_counts[gt_tp - 1] += 1

        ap = np.concatenate(act_preds, axis=0)
        at = np.concatenate(act_tgts, axis=0)
        rp = np.concatenate(reg_preds, axis=0)
        rt = np.concatenate(reg_tgts, axis=0)
        pp = np.concatenate(pol_preds, axis=0)
        pt = np.concatenate(pol_tgts, axis=0)

        active_mask = at
        lsih_metrics[split_name] = {
            "segment_activity_acc": float(np.mean(ap == at)),
            "regime_acc_all": float(np.mean(rp == rt)),
            "regime_acc_active": float(np.mean(rp[active_mask] == rt[active_mask])) if active_mask.any() else 0.0,
            "polarity_acc_active": float(np.mean(pp[active_mask] == pt[active_mask])) if active_mask.any() else 0.0,
        }

    attr_mat_norm = attr_mat / np.maximum(attr_counts[:, None], 1)
    sub_attr_norm = sub_attr / np.maximum(attr_counts[:, None], 1)
    # Order sub-kernels by topology group (1..4) and fold +/- polarity pairs if K=16 -> 8 or keep all K
    k_topo_np = plugin.kernel_topo.cpu().numpy()
    order_idx = np.concatenate([np.where(k_topo_np == kt)[0] for kt in range(1, 5)])
    sub_attr_ord = sub_attr_norm[:, order_idx]
    group_sizes = [int((k_topo_np == kt).sum()) for kt in range(1, 5)]

    summary = {
        "topo_results": topo_results,
        "band_results": band_results,
        "lsih_metrics": lsih_metrics,
        "kernel_attribution_matrix": attr_mat_norm.tolist(),
    }
    (OUT / "interp_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # 3. Plot the three-panel appendix figure using the shared helper.
    sys.path.insert(0, str(ROOT / "scripts" / "vis"))
    from plot_app_interpretability import plot_interpretability
    plot_interpretability(
        summary,
        ASSETS / "fig_app_interpretability.png",
        ASSETS / "fig_app_interpretability.pdf",
    )
    print("Saved fig_app_interpretability PNG + PDF")


if __name__ == "__main__":
    main()