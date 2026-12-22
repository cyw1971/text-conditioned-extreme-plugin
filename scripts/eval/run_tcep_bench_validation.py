"""ConTSG-Bench Style Benchmark Validation Suite for TCEP-Bench v1.0 & SynthExt.

Runs three complementary validation checks:
  1. Evaluator Reliability & Oracle Ceiling:
     - Held-out SynthExt test_id Attribute Evaluator accuracy (dir, cyc, seg_topo, seg_reg, ACCR-All)
     - Held-out CTTP positive vs. mismatched negative similarity gap & retrieval R@1 / R@5 / R@10
  2. Diagnostic Monotonicity under Controlled Physical Perturbations (SynthExt test_extreme GT):
     - Local event amplitude scaling alpha in {1.0, 0.75, 0.50, 0.25, 0.0}
     - Local event timing shift dt in {0, 8, 16, 32} steps
     - Polarity inversion (r_gt -> -r_gt)
  3. Anti-Reward-Hacking (Necessity of Dual-Axis Protocol):
     - Hack A: Global DC offset (+2.0) on VerbalTS Host
     - Hack B: Unconditional random spikes across all 3 segments on VerbalTS Host
     - Compared against GT Oracle and SpecEX

Saves full JSON report to outputs/tcep_bench_validation.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
for p in ("src", "scripts", "scripts/train", "scripts/eval", "scripts/archive"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_synthex import eval_accr, eval_cttp_and_jftsd
from eval_tcep_bench_v1 import CKPT_DIR, compute_extrinsic_physics
from run_synthex_unified_both import eval_arr
from synthex.eval_models import SynthEXAttributeEvaluator, SynthEXCTTP, extract_gt_targets, tokenize_text

DATA = ROOT / "data" / "synth-ex"
OUT_JSON = ROOT / "outputs" / "tcep_bench_validation.json"


def eval_full(arr: np.ndarray, sp: str, gt_x: np.ndarray, meta: dict, device: torch.device) -> dict:
    r = eval_arr(arr, sp, device)
    ex = compute_extrinsic_physics(arr, gt_x, meta)
    return {
        "CTTP": float(r["CTTP"]),
        "J-FTSD": float(r["J-FTSD"]),
        "ACCR-All": float(r["ACCR-All"]),
        "Ext-Hit": float(r["Extreme-Hit"]),
        "Seg-Acc": float(r["ACCR-Seg"]),
        "Amp-MAE": float(ex["Amp-MAE"]),
    }


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    report = {}

    # ==================== 1. Evaluator Reliability (Held-out test_id) ====================
    print("\n=== 1. Evaluator Reliability (SynthExt test_id GT) ===", flush=True)
    gt_id = np.squeeze(np.load(DATA / "test_id_ts.npy")).astype(np.float32)
    caps_id = [str(c) for c in np.load(DATA / "test_id_text_caps.npy", allow_pickle=True)]
    meta_id = dict(np.load(DATA / "test_id_meta_gt.npz"))

    # Attribute Evaluator held-out accuracy
    attr_eval = SynthEXAttributeEvaluator().to(device)
    ackpt = torch.load(CKPT_DIR / "attr_eval_synthex.pt", map_location=device, weights_only=False)
    attr_eval.load_state_dict(ackpt["model"] if isinstance(ackpt, dict) and "model" in ackpt else ackpt)
    attr_eval.eval()
    tgt_id = extract_gt_targets(meta_id)
    ao = attr_eval(torch.from_numpy(gt_id).to(device))
    acc_dir = float((ao["dir_logits"].argmax(-1).cpu().numpy() == tgt_id["dir_id"]).mean())
    acc_cyc = float((ao["cyc_logits"].argmax(-1).cpu().numpy() == tgt_id["cycles"]).mean())
    acc_topo = float((ao["seg_topo_logits"].argmax(-1).cpu().numpy() == tgt_id["seg_topo"]).mean())
    acc_reg = float((ao["seg_reg_logits"].argmax(-1).cpu().numpy() == tgt_id["seg_reg"]).mean())
    accr_gt = eval_accr(gt_id, meta_id, device)

    # CTTP retrieval & pos-vs-neg separation
    cttp_ckpt = torch.load(CKPT_DIR / "cttp_synthex.pt", map_location=device, weights_only=False)
    vocab = cttp_ckpt["vocab"]
    cttp = SynthEXCTTP(vocab_size=len(vocab), emb_dim=128, hidden=128).to(device)
    cttp.load_state_dict(cttp_ckpt["model"])
    cttp.eval()
    c_ids, c_m, _ = tokenize_text(caps_id, vocab=vocab)
    z_ts = torch.cat([cttp.get_ts_embedding(torch.from_numpy(gt_id[i : i + 256]).to(device)) for i in range(0, len(gt_id), 256)], dim=0)
    z_tx = torch.cat([cttp.get_text_embedding(torch.from_numpy(c_ids[i : i + 256]).to(device), torch.from_numpy(c_m[i : i + 256]).to(device)) for i in range(0, len(gt_id), 256)], dim=0)
    sim = (z_ts @ z_tx.T).cpu().numpy() * 100.0  # (1000, 1000)
    pos_sim = np.diag(sim)
    neg_sim = sim[~np.eye(len(sim), dtype=bool)]
    ranks = np.argsort(-sim, axis=1)
    gt_idx = np.arange(len(sim))[:, None]
    r1 = float((ranks[:, :1] == gt_idx).any(axis=1).mean())
    r5 = float((ranks[:, :5] == gt_idx).any(axis=1).mean())
    r10 = float((ranks[:, :10] == gt_idx).any(axis=1).mean())
    r50 = float((ranks[:, :50] == gt_idx).any(axis=1).mean())

    report["evaluator_reliability"] = {
        "attr_dir_acc": acc_dir,
        "attr_cyc_acc": acc_cyc,
        "attr_seg_topo_acc": acc_topo,
        "attr_seg_reg_acc": acc_reg,
        "oracle_ACCR_All": float(accr_gt["ACCR-All"]),
        "cttp_pos_mean": float(pos_sim.mean()),
        "cttp_pos_std": float(pos_sim.std()),
        "cttp_neg_mean": float(neg_sim.mean()),
        "cttp_neg_std": float(neg_sim.std()),
        "cttp_R@1": r1,
        "cttp_R@5": r5,
        "cttp_R@10": r10,
        "cttp_R@50": r50,
    }
    print(f"  AttrEval (held-out test_id): dir={acc_dir:.4f} cyc={acc_cyc:.4f} topo={acc_topo:.4f} reg={acc_reg:.4f} | Oracle ACCR-All={accr_gt['ACCR-All']:.4f}")
    print(f"  CTTP (1000-way retrieval): pos={pos_sim.mean():.2f}±{pos_sim.std():.2f} vs neg={neg_sim.mean():.2f}±{neg_sim.std():.2f} | R@1={r1:.3f} R@5={r5:.3f} R@10={r10:.3f} R@50={r50:.3f}")

    # ==================== 2. Monotonic Diagnostic Sensitivity (test_extreme GT) ====================
    print("\n=== 2. Controlled Perturbation Sensitivity (SynthExt test_extreme GT) ===", flush=True)
    gt_ex = np.squeeze(np.load(DATA / "test_extreme_ts.npy")).astype(np.float32)
    meta_ex = dict(np.load(DATA / "test_extreme_meta_gt.npz"))
    b_gt = meta_ex["b_gt"].astype(np.float32)
    r_gt = gt_ex - b_gt

    amp_sweep = {}
    for alpha in (1.0, 0.75, 0.50, 0.25, 0.0):
        arr = b_gt + alpha * r_gt
        res = eval_full(arr, "test_extreme", gt_ex, meta_ex, device)
        amp_sweep[f"alpha_{alpha:.2f}"] = res
        print(f"  [Amp alpha={alpha:.2f}] CTTP={res['CTTP']:5.2f} | J={res['J-FTSD']:.3f} | ACCR={res['ACCR-All']:.4f} | Ext={res['Ext-Hit']:.3f} | Seg={res['Seg-Acc']:.3f} | Amp={res['Amp-MAE']:.3f}", flush=True)

    shift_sweep = {}
    for dt in (0, 8, 16, 32):
        arr = b_gt + np.roll(r_gt, dt, axis=1)
        res = eval_full(arr, "test_extreme", gt_ex, meta_ex, device)
        shift_sweep[f"shift_{dt}"] = res
        print(f"  [Shift dt={dt:2d}  ] CTTP={res['CTTP']:5.2f} | J={res['J-FTSD']:.3f} | ACCR={res['ACCR-All']:.4f} | Ext={res['Ext-Hit']:.3f} | Seg={res['Seg-Acc']:.3f} | Amp={res['Amp-MAE']:.3f}", flush=True)

    pol_flip = eval_full(b_gt - r_gt, "test_extreme", gt_ex, meta_ex, device)
    print(f"  [Polarity Flip] CTTP={pol_flip['CTTP']:5.2f} | J={pol_flip['J-FTSD']:.3f} | ACCR={pol_flip['ACCR-All']:.4f} | Ext={pol_flip['Ext-Hit']:.3f} | Seg={pol_flip['Seg-Acc']:.3f} | Amp={pol_flip['Amp-MAE']:.3f}", flush=True)

    report["perturbation_sensitivity"] = {
        "amplitude_attenuation": amp_sweep,
        "timing_shift": shift_sweep,
        "polarity_flip": pol_flip,
    }

    # ==================== 3. Anti-Reward-Hacking (Dual-Axis Necessity) ====================
    print("\n=== 3. Anti-Reward-Hacking Test (VerbalTS Host on test_extreme) ===", flush=True)
    host_ex = np.squeeze(np.load(ROOT / "outputs/verbalts_qwen_host/gen_test_extreme.npy")).astype(np.float32)
    res_host = eval_full(host_ex, "test_extreme", gt_ex, meta_ex, device)

    # Hack A: Global DC offset (+2.0)
    hack_dc = host_ex + 2.0
    res_dc = eval_full(hack_dc, "test_extreme", gt_ex, meta_ex, device)

    # Hack B: Unconditional random spikes (+3.0 Gaussian bumps in all 3 segments)
    rng = np.random.default_rng(0)
    t_grid = np.arange(128, dtype=np.float32)
    hack_spk = host_ex.copy()
    for i in range(len(hack_spk)):
        for c0 in (21, 63, 106):
            c = c0 + rng.integers(-8, 9)
            sgn = rng.choice([-1.0, 1.0])
            hack_spk[i] += sgn * 3.0 * np.exp(-0.5 * ((t_grid - c) / 2.2) ** 2)
    res_spk = eval_full(hack_spk, "test_extreme", gt_ex, meta_ex, device)

    for tag, res in (("Host (base)", res_host), ("Hack A (+2.0 DC)", res_dc), ("Hack B (Rand Spikes)", res_spk)):
        print(f"  [{tag:20s}] CTTP={res['CTTP']:5.2f} | J={res['J-FTSD']:.3f} | ACCR={res['ACCR-All']:.4f} | Ext={res['Ext-Hit']:.3f} | Seg={res['Seg-Acc']:.3f} | Amp={res['Amp-MAE']:.3f}", flush=True)

    report["anti_reward_hacking"] = {
        "host_base": res_host,
        "hack_dc_offset": res_dc,
        "hack_random_spikes": res_spk,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
