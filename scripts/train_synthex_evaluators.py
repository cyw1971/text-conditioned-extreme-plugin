"""Train and validate frozen Synth-EX evaluators (CTTP + AttributeEvaluator).

Run on XEC single RTX 4090 (or any CUDA GPU):
    python scripts/train_synthex_evaluators.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthex.eval_models import (
    SynthEXAttributeEvaluator,
    SynthEXCTTP,
    extract_gt_targets,
    tokenize_text,
)

DATA = ROOT / "data" / "synth-ex"
CKPT_DIR = ROOT / "checkpoints" / "evaluators"


def train_cttp(device: torch.device) -> dict:
    train_x = torch.from_numpy(np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32))
    val_x = torch.from_numpy(np.load(DATA / "val_ts.npy")[:, :, 0].astype(np.float32))
    train_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    val_caps = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]

    tr_ids, tr_mask, vocab = tokenize_text(train_caps)
    va_ids, va_mask, _ = tokenize_text(val_caps, vocab=vocab)

    tr_loader = DataLoader(
        TensorDataset(train_x, torch.from_numpy(tr_ids), torch.from_numpy(tr_mask)),
        batch_size=256,
        shuffle=True,
        drop_last=True,
    )
    va_loader = DataLoader(
        TensorDataset(val_x, torch.from_numpy(va_ids), torch.from_numpy(va_mask)),
        batch_size=256,
        shuffle=False,
    )

    model = SynthEXCTTP(vocab_size=len(vocab), emb_dim=128, hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)

    best_val = float("inf")
    for epoch in range(1, 26):
        model.train()
        tr_losses = []
        for xb, ib, mb in tr_loader:
            xb, ib, mb = xb.to(device), ib.to(device), mb.to(device)
            loss, _, _ = model(xb, ib, mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_losses.append(float(loss.detach()))
        sched.step()

        model.eval()
        va_losses, diag_sims = [], []
        with torch.no_grad():
            for xb, ib, mb in va_loader:
                xb, ib, mb = xb.to(device), ib.to(device), mb.to(device)
                loss, z_ts, z_txt = model(xb, ib, mb)
                va_losses.append(float(loss.detach()))
                diag_sims.append((z_ts * z_txt).sum(dim=-1).mean().item())
        va_loss = float(np.mean(va_losses))
        diag = float(np.mean(diag_sims))
        if va_loss < best_val:
            best_val = va_loss
            torch.save({"model": model.state_dict(), "vocab": vocab}, CKPT_DIR / "cttp_synthex.pt")
        if epoch % 5 == 0 or epoch == 1:
            print(f"[CTTP] epoch {epoch:02d} train_loss={np.mean(tr_losses):.4f} val_loss={va_loss:.4f} val_diag_sim={diag:.4f}")

    return {"best_val_loss": best_val}


def train_attr_eval(device: torch.device) -> dict:
    train_x = torch.from_numpy(np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32))
    val_x = torch.from_numpy(np.load(DATA / "val_ts.npy")[:, :, 0].astype(np.float32))
    tr_gt = extract_gt_targets(dict(np.load(DATA / "train_meta_gt.npz")))
    va_gt = extract_gt_targets(dict(np.load(DATA / "val_meta_gt.npz")))

    tr_loader = DataLoader(
        TensorDataset(
            train_x,
            torch.from_numpy(tr_gt["dir_id"]),
            torch.from_numpy(tr_gt["cycles"]),
            torch.from_numpy(tr_gt["seg_topo"]),
            torch.from_numpy(tr_gt["seg_reg"]),
        ),
        batch_size=256,
        shuffle=True,
    )

    model = SynthEXAttributeEvaluator(hidden=96).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

    best_acc = 0.0
    best_stats = {}
    for epoch in range(1, 31):
        model.train()
        for xb, db, cb, tb, rb in tr_loader:
            xb, db, cb, tb, rb = xb.to(device), db.to(device), cb.to(device), tb.to(device), rb.to(device)
            out = model(xb)
            loss = (
                F.cross_entropy(out["dir_logits"], db)
                + F.cross_entropy(out["cyc_logits"], cb)
                + F.cross_entropy(out["seg_topo_logits"].view(-1, 9), tb.view(-1))
                + F.cross_entropy(out["seg_reg_logits"].view(-1, 3), rb.view(-1))
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            out = model(val_x.to(device))
            dir_acc = float((out["dir_logits"].argmax(-1).cpu().numpy() == va_gt["dir_id"]).mean())
            cyc_acc = float((out["cyc_logits"].argmax(-1).cpu().numpy() == va_gt["cycles"]).mean())
            topo_acc = float((out["seg_topo_logits"].argmax(-1).cpu().numpy() == va_gt["seg_topo"]).mean())
            reg_acc = float((out["seg_reg_logits"].argmax(-1).cpu().numpy() == va_gt["seg_reg"]).mean())
            mean_acc = (dir_acc + cyc_acc + topo_acc + reg_acc) / 4.0
        if mean_acc > best_acc:
            best_acc = mean_acc
            best_stats = {"dir_acc": dir_acc, "cyc_acc": cyc_acc, "seg_topo_acc": topo_acc, "seg_reg_acc": reg_acc}
            torch.save({"model": model.state_dict(), "val_stats": best_stats}, CKPT_DIR / "attr_eval_synthex.pt")
        if epoch % 5 == 0 or epoch == 1:
            print(f"[AttrEval] epoch {epoch:02d} dir={dir_acc:.4f} cyc={cyc_acc:.4f} topo={topo_acc:.4f} reg={reg_acc:.4f}")

    return best_stats


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Synth-EX evaluators on {device}")
    cttp_info = train_cttp(device)
    attr_info = train_attr_eval(device)
    summary = {"cttp": cttp_info, "attr_evaluator_val_recovery": attr_info}
    (CKPT_DIR / "val_sanity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved evaluator checkpoints & val_sanity.json:", summary)


if __name__ == "__main__":
    main()
