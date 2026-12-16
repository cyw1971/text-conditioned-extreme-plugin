"""Run SIST baseline (TopK-SAE + 9-class morphology/3-class regime steering) on VerbalTS-Qwen3
across ALL 4 Synth-EX splits (test_id, test_extreme, test_morph_sub, test_cf) and evaluate with
TCEP-Bench v1.0 (10 unified metrics + Synth-EX Diagnostic Suite).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_synthex import eval_accr, eval_cttp_and_jftsd
from eval_tcep_bench_v1 import CKPT_DIR, acf_vec, compute_cf_metrics, compute_diagnostics, compute_extrinsic_physics
from run_sist_baseline_synthex import (
    SegLatentClassifier,
    TopKSparseAutoencoder,
    collect_activations,
    sample_with_sist,
)
from synthex.eval_models import SynthEXAttributeEvaluator, extract_gt_targets
from train_verbalts_qwen_host import SynthEXVerbalTSQwen

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
HOST_CKPT = ROOT / "outputs" / "verbalts_qwen_host" / "best.pt"
OUT = ROOT / "outputs" / "sist_vs_ours_verbalts"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(HOST_CKPT, map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    host.to(device)
    host.eval()

    tr_x = np.transpose(np.load(DATA / "train_ts.npy").astype(np.float32), (0, 2, 1))
    va_x = np.transpose(np.load(DATA / "val_ts.npy").astype(np.float32), (0, 2, 1))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    q_va = torch.load(QWEN_CACHE / "val.pt", map_location="cpu", weights_only=False)
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    va_meta = dict(np.load(DATA / "val_meta_gt.npz"))

    print("1. Collecting VerbalTS-Qwen3 residual_layers[2] activations...", flush=True)
    tr_h, tr_idx = collect_activations(host, tr_x, q_tr["feats"], q_tr["masks"], device, max_n=8000)
    va_h, va_idx = collect_activations(host, va_x, q_va["feats"], q_va["masks"], device, max_n=1000)
    C = tr_h.shape[-1]

    torch.manual_seed(0)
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

    with torch.no_grad():
        z_tr = torch.cat([sae.encode(tr_h[i : i + 256].to(device)).cpu() for i in range(0, len(tr_h), 256)], dim=0)
        z_va = torch.cat([sae.encode(va_h[i : i + 256].to(device)).cpu() for i in range(0, len(va_h), 256)], dim=0)

    tr_gt = extract_gt_targets({k: v[tr_idx.numpy()] for k, v in tr_meta.items()})
    va_gt = extract_gt_targets({k: v[va_idx.numpy()] for k, v in va_meta.items()})
    clf = SegLatentClassifier(latent_dim=256, hidden=128).to(device)
    opt_c = torch.optim.AdamW(clf.parameters(), lr=2e-3, weight_decay=1e-4)
    best_va = 0.0
    for _ in range(1, 21):
        clf.train()
        for zb, tb, rb in DataLoader(TensorDataset(z_tr, torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True):
            zb, tb, rb = zb.to(device), tb.to(device), rb.to(device)
            tl, rl = clf(zb)
            loss = F.cross_entropy(tl.view(-1, 9), tb.view(-1)) + F.cross_entropy(rl.view(-1, 3), rb.view(-1))
            opt_c.zero_grad(set_to_none=True); loss.backward(); opt_c.step()
        clf.eval()
        with torch.no_grad():
            tl, rl = clf(z_va.to(device))
            acc = 0.5 * (float((tl.argmax(-1).cpu().numpy() == va_gt["seg_topo"]).mean()) + float((rl.argmax(-1).cpu().numpy() == va_gt["seg_reg"]).mean()))
            if acc > best_va:
                best_va = acc
                torch.save(clf.state_dict(), OUT / "sist_clf.pt")
    clf.load_state_dict(torch.load(OUT / "sist_clf.pt", map_location=device, weights_only=False))
    clf.eval()
    print(f"2. Trained SIST SAE + 9-class CLF (val_acc={best_va:.4f})", flush=True)

    attr_eval = SynthEXAttributeEvaluator().to(device)
    attr_ckpt = torch.load(CKPT_DIR / "attr_eval_synthex.pt", map_location=device, weights_only=False)
    attr_eval.load_state_dict(attr_ckpt["model"] if isinstance(attr_ckpt, dict) and "model" in attr_ckpt else attr_ckpt)
    attr_eval.eval()

    all_v1 = {}
    for sp in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
        caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
        meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        gt_x = np.load(DATA / f"{sp}_ts.npy").astype(np.float32)[:, :, 0]
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gen = sample_with_sist(host, sae, clf, q_sp["feats"], q_sp["masks"], meta, eta=5.0, steer_k=32, max_step=0.5, device=device, seed=0)
        np.save(OUT / f"gen_sist_{sp}.npy", gen)

        dist = eval_cttp_and_jftsd(gen, caps, device)
        accr = eval_accr(gen, meta, device)
        ext = compute_extrinsic_physics(gen, gt_x, meta)
        diag = compute_diagnostics(gen, meta, attr_eval, device)
        acf_mae = float(np.mean(np.abs(acf_vec(gen) - acf_vec(gt_x))))
        row = {
            "ACF-MAE": acf_mae,
            "FID": dist["FID"],
            "Ext-Hit": ext["Ext-Hit"],
            "Sub-Comp": ext["Sub-Comp"],
            "Delta-Sev": ext["Delta-Sev"],
            "Seg-Acc": accr["ACCR-Seg"],
            "Amp-MAE": ext["Amp-MAE"],
            "CTTP": dist["CTTP"],
            "J-FTSD": dist["J-FTSD"],
            "ACCR-All": accr["ACCR-All"],
            **diag,
        }
        if sp == "test_cf":
            row.update(compute_cf_metrics(gen, meta))
        all_v1[sp] = row
        print(f"  [SIST {sp:14s}] ACF={row['ACF-MAE']:.4f} FID={row['FID']:.3f} Ext={row.get('Ext-Hit') or 0:.3f} Sub={row.get('Sub-Comp') or 0:.3f} Seg={row['Seg-Acc']:.3f} Amp={row['Amp-MAE']:.3f} CTTP={row['CTTP']:.2f} J={row['J-FTSD']:.3f} ACCR={row['ACCR-All']:.4f} | TopoF1={row['Topo-Macro-F1']:.3f} Asym={row.get('Asymmetry-Acc') or 0:.3f}", flush=True)

    (OUT / "sist_tcep_v1_all4.json").write_text(json.dumps(all_v1, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'sist_tcep_v1_all4.json'}", flush=True)


if __name__ == "__main__":
    main()
