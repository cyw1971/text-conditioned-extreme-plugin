"""3-seed (seeds=[0, 7, 42]) VerbalTS + SIST evaluation on all 4 SynthExt splits."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
for p in ("src", "scripts", "scripts/train", "scripts/eval", "scripts/archive"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_tcep_bench_v1 import compute_extrinsic_physics
from run_sist_baseline_synthex import (
    SegLatentClassifier,
    TopKSparseAutoencoder,
    collect_activations,
    sample_with_sist,
)
from run_synthex_unified_both import eval_arr
from train_verbalts_qwen_host import SynthEXVerbalTSQwen

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT_JSON = ROOT / "outputs" / "synthex_sist_3seed.json"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")
SEEDS = [0, 7, 42]
METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Extreme-Hit", "ACCR-Seg", "Amp-MAE")


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vckpt = torch.load(ROOT / "outputs/verbalts_qwen_host/best.pt", map_location=device, weights_only=False)
    vhost = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"]).to(device)
    vhost.load_state_dict(vckpt["model"])
    vhost.eval()

    tr_x = np.transpose(np.load(DATA / "train_ts.npy").astype(np.float32), (0, 2, 1))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)

    torch.manual_seed(0)
    tr_h, _ = collect_activations(vhost, tr_x, q_tr["feats"], q_tr["masks"], device, max_n=8000)
    C = tr_h.shape[-1]
    sae = TopKSparseAutoencoder(input_dim=C, latent_dim=256, topk_k=48).to(device)
    with torch.no_grad():
        flat_tr = tr_h.reshape(-1, C)
        sae.mu_h.copy_(flat_tr.mean(0).to(device))
        sae.sigma_h.copy_(flat_tr.std(0).clamp_min(1e-4).to(device))
    opt_s = torch.optim.AdamW(sae.parameters(), lr=1e-3)
    for _ in range(1, 16):
        sae.train()
        for (hb,) in DataLoader(TensorDataset(tr_h), batch_size=256, shuffle=True):
            hb = hb.to(device)
            hr, _ = sae(hb)
            loss = F.mse_loss(hr, hb)
            opt_s.zero_grad(set_to_none=True); loss.backward(); opt_s.step()
            with torch.no_grad():
                sae.W_dec.div_(sae.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    sae.eval()

    clf = SegLatentClassifier(latent_dim=256, hidden=128).to(device)
    clf.load_state_dict(torch.load(ROOT / "outputs/sist_vs_ours_verbalts/sist_clf.pt", map_location=device, weights_only=False))
    clf.eval()

    out = {}
    for sp in SPLITS:
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gt_sp = np.squeeze(np.load(DATA / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        per_seed = []
        for s in SEEDS:
            arr = sample_with_sist(vhost, sae, clf, q_sp["feats"], q_sp["masks"], meta_sp, eta=5.0, steer_k=32, max_step=0.5, device=device, seed=s)
            r = eval_arr(arr, sp, device)
            ex = compute_extrinsic_physics(arr, gt_sp, meta_sp)
            r["Amp-MAE"] = float(ex["Amp-MAE"])
            per_seed.append({m: float(r[m]) for m in METRICS})
        m = {k: float(np.mean([d[k] for d in per_seed])) for k in METRICS}
        sd = {k: float(np.std([d[k] for d in per_seed], ddof=0)) for k in METRICS}
        out[sp] = {"per_seed": per_seed, "mean": m, "std": sd}
        print(f"[{sp:14s}] CTTP={m['CTTP']:.2f}±{sd['CTTP']:.2f} | J={m['J-FTSD']:.3f}±{sd['J-FTSD']:.3f} | ACCR={m['ACCR-All']:.4f}±{sd['ACCR-All']:.4f} | Ext={m['Extreme-Hit']:.3f}±{sd['Extreme-Hit']:.3f} | Seg={m['ACCR-Seg']:.3f}±{sd['ACCR-Seg']:.3f} | Amp={m['Amp-MAE']:.3f}±{sd['Amp-MAE']:.3f}", flush=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
