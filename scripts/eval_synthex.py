"""Unified evaluation script for Synth-EX: CTTP, FID, J-FTSD, and Multi-Condition ACCR.

Usage:
    python scripts/eval_synthex.py --split test_extreme --gen outputs/verbalts_base/gen_test_extreme.npy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthex.eval_models import (
    SynthEXAttributeEvaluator,
    SynthEXCTTP,
    encode_seg_class,
    extract_gt_targets,
    tokenize_text,
)
from synthex.generator import REGIME_EXT, REGIME_NONE, REGIME_SUB, TOPO_DOUBLE

DATA = ROOT / "data" / "synth-ex"
CKPT_DIR = ROOT / "checkpoints" / "evaluators"
REG = 1e-4


def frechet_distance(mu1: np.ndarray, sig1: np.ndarray, mu2: np.ndarray, sig2: np.ndarray) -> float:
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sig1.dot(sig2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sig1) + np.trace(sig2) - 2.0 * np.trace(covmean))


def stats(emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    emb = emb.astype(np.float64)
    cov = np.cov(emb, rowvar=False) + np.eye(emb.shape[1]) * REG
    return emb.mean(axis=0), cov


@torch.no_grad()
def eval_cttp_and_jftsd(
    gen_x: np.ndarray,
    split_caps: list[str],
    device: torch.device,
) -> dict[str, float]:
    ckpt = torch.load(CKPT_DIR / "cttp_synthex.pt", map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    model = SynthEXCTTP(vocab_size=len(vocab), emb_dim=128, hidden=128).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    def _emb_ts(arr: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(arr), 256):
            xb = torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)
            out.append(model.get_ts_embedding(xb).cpu().numpy())
        return np.concatenate(out, axis=0)

    def _emb_txt(caps: list[str]) -> np.ndarray:
        ids, mask, _ = tokenize_text(caps, vocab=vocab)
        out = []
        for i in range(0, len(caps), 256):
            ib = torch.from_numpy(ids[i : i + 256]).to(device)
            mb = torch.from_numpy(mask[i : i + 256]).to(device)
            out.append(model.get_text_embedding(ib, mb).cpu().numpy())
        return np.concatenate(out, axis=0)

    train_x = np.load(DATA / "train_ts.npy")[:, :, 0]
    train_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    ref_ts = _emb_ts(train_x)
    ref_txt = _emb_txt(train_caps)
    mu_fid, cov_fid = stats(ref_ts)
    mu_jf, cov_jf = stats(np.concatenate([ref_ts, ref_txt], axis=1))

    gen_ts = _emb_ts(gen_x)
    sp_txt = _emb_txt(split_caps)
    gen_joint = np.concatenate([gen_ts, sp_txt], axis=1)

    cttp_score = float(np.mean(np.sum(gen_ts * sp_txt, axis=-1)) * 100.0)
    fid_score = frechet_distance(mu_fid, cov_fid, *stats(gen_ts))
    jftsd_score = frechet_distance(mu_jf, cov_jf, *stats(gen_joint))
    return {"CTTP": cttp_score, "FID": fid_score, "J-FTSD": jftsd_score}


@torch.no_grad()
def eval_accr(gen_x: np.ndarray, meta: dict[str, np.ndarray], device: torch.device) -> dict[str, float]:
    ckpt = torch.load(CKPT_DIR / "attr_eval_synthex.pt", map_location=device, weights_only=False)
    model = SynthEXAttributeEvaluator(hidden=96).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    gt = extract_gt_targets(meta)
    preds_dir, preds_cyc, preds_topo, preds_reg = [], [], [], []
    for i in range(0, len(gen_x), 256):
        xb = torch.from_numpy(gen_x[i : i + 256].astype(np.float32)).to(device)
        out = model(xb)
        preds_dir.append(out["dir_logits"].argmax(-1).cpu().numpy())
        preds_cyc.append(out["cyc_logits"].argmax(-1).cpu().numpy())
        preds_topo.append(out["seg_topo_logits"].argmax(-1).cpu().numpy())
        preds_reg.append(out["seg_reg_logits"].argmax(-1).cpu().numpy())

    p_dir = np.concatenate(preds_dir)
    p_cyc = np.concatenate(preds_cyc)
    p_topo = np.concatenate(preds_topo)
    p_reg = np.concatenate(preds_reg)

    dir_ok = p_dir == gt["dir_id"]
    cyc_ok = p_cyc == gt["cycles"]
    topo_ok = p_topo == gt["seg_topo"]

    # Regime accuracy only on segments where intensity is explicitly specified in caption
    # (either no event -> REGIME_NONE, or event with hide_int == False)
    reg_eval_mask = (gt["seg_reg"] == REGIME_NONE) | (~gt["seg_hide_int"])
    reg_ok = p_reg == gt["seg_reg"]

    # Unified Atomic Satisfaction (ACCR-All):
    # Every sample has 2 global conditions + 3 segment topology conditions + explicit regime conditions
    atomic_scores = []
    for i in range(len(gen_x)):
        hits = [float(dir_ok[i]), float(cyc_ok[i])]
        for s in range(3):
            hits.append(float(topo_ok[i, s]))
            if reg_eval_mask[i, s]:
                hits.append(float(reg_ok[i, s]))
        atomic_scores.append(np.mean(hits))

    # Specialized sub-recalls
    ext_mask = (gt["seg_reg"] == REGIME_EXT) & (~gt["seg_hide_int"])
    sub_mask = (gt["seg_reg"] == REGIME_SUB) & (~gt["seg_hide_int"])
    none_mask = gt["seg_reg"] == REGIME_NONE
    dbl_pos = encode_seg_class(TOPO_DOUBLE, 1)
    dbl_neg = encode_seg_class(TOPO_DOUBLE, -1)
    dbl_mask = (gt["seg_topo"] == dbl_pos) | (gt["seg_topo"] == dbl_neg)

    return {
        "ACCR-All": float(np.mean(atomic_scores)),
        "ACCR-Seg": float(topo_ok.mean()),
        "ACCR-Regime": float(reg_ok[reg_eval_mask].mean()) if np.any(reg_eval_mask) else float("nan"),
        "ACCR-Bg": float(0.5 * (dir_ok.mean() + cyc_ok.mean())),
        "Extreme-Hit": float(reg_ok[ext_mask].mean()) if np.any(ext_mask) else float("nan"),
        "Sub-Compliance": float(reg_ok[sub_mask].mean()) if np.any(sub_mask) else float("nan"),
        "Double-Peak-Recall": float(topo_ok[dbl_mask].mean()) if np.any(dbl_mask) else float("nan"),
        "False-Trigger-Rate": float((p_topo[none_mask] != 0).mean()) if np.any(none_mask) else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["val", "test_id", "test_extreme", "test_morph_sub", "test_cf"])
    parser.add_argument("--gen", required=True, help="Path to generated .npy (N, 128) or (N, 128, 1)")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = np.load(args.gen)
    if gen.ndim == 3 and gen.shape[-1] == 1:
        gen = gen[..., 0]

    caps = [str(c) for c in np.load(DATA / f"{args.split}_text_caps.npy", allow_pickle=True)]
    meta = dict(np.load(DATA / f"{args.split}_meta_gt.npz"))
    assert gen.shape[0] == len(caps), f"Shape mismatch: gen {gen.shape[0]} vs {len(caps)}"

    dist_metrics = eval_cttp_and_jftsd(gen, caps, device)
    accr_metrics = eval_accr(gen, meta, device)
    res = {"split": args.split, **dist_metrics, **accr_metrics}
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
