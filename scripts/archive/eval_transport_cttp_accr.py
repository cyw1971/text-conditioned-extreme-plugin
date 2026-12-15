"""Train Transportation CTTP & Attribute Evaluator and evaluate CTTP, J-FTSD, FID, ACCR-All."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthex.eval_models import SynthEXCTTP, encode_seg_class, tokenize_text
from synthex.generator import REGIME_EXT, REGIME_NONE, REGIME_SUB

DATA = ROOT / "data" / "e4gen-transport"
CKPT_DIR = ROOT / "checkpoints" / "evaluators_transport"
OUT_EVAL = ROOT / "outputs" / "transport_plugin_v31"
REG = 1e-4


class TransportAttrEvaluator(nn.Module):
    """1D ResNet-style attribute evaluator for Transportation (3-segment topology & regime)."""

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.seg_head_topo = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 9))
        self.seg_head_reg = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.stem(x.unsqueeze(1))  # (B, H, 128)
        seg_bounds = ((0, 42), (42, 85), (85, 128))
        seg_feats = torch.stack([h[:, :, s:e].mean(dim=-1) for s, e in seg_bounds], dim=1)  # (B, 3, H)
        return {
            "seg_topo_logits": self.seg_head_topo(seg_feats),
            "seg_reg_logits": self.seg_head_reg(seg_feats),
        }


def extract_transport_targets(meta: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    n = meta["ev_valid"].shape[0]
    seg_topo = np.zeros((n, 3), dtype=np.int64)
    seg_reg = np.zeros((n, 3), dtype=np.int64)
    valid = meta["ev_valid"]
    centers = meta["ev_center"]
    topos = meta["ev_topology"]
    pols = meta["ev_polarity"]
    raw_ts = meta["raw_ts"]
    r_gt = meta["r_gt"]
    for i in range(n):
        for j in range(valid.shape[1]):
            if not valid[i, j]:
                continue
            c = int(centers[i, j])
            seg = 0 if c < 42 else (1 if c < 85 else 2)
            seg_topo[i, seg] = encode_seg_class(int(topos[i, j]), int(pols[i, j]))
            is_severe = (raw_ts[i, c] >= 0.16) or (r_gt[i, c] >= 2.2)
            seg_reg[i, seg] = REGIME_EXT if is_severe else REGIME_SUB
    return {"seg_topo": seg_topo, "seg_reg": seg_reg}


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


def train_evaluators(device: torch.device) -> dict:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tr_x = torch.from_numpy(np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32))
    va_x = torch.from_numpy(np.load(DATA / "val_ts.npy")[:, :, 0].astype(np.float32))
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]

    tr_ids, tr_mask, vocab = tokenize_text(tr_caps)
    va_ids, va_mask, _ = tokenize_text(va_caps, vocab=vocab)

    # 1. CTTP
    cttp = SynthEXCTTP(vocab_size=len(vocab), emb_dim=128, hidden=128).to(device)
    opt = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
    tr_loader = DataLoader(TensorDataset(tr_x, torch.from_numpy(tr_ids), torch.from_numpy(tr_mask)), batch_size=64, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(va_x, torch.from_numpy(va_ids), torch.from_numpy(va_mask)), batch_size=64, shuffle=False)

    best_val_cttp = float("inf")
    best_diag = 0.0
    for ep in range(1, 36):
        cttp.train()
        for xb, ib, mb in tr_loader:
            xb, ib, mb = xb.to(device), ib.to(device), mb.to(device)
            loss, _, _ = cttp(xb, ib, mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        cttp.eval()
        vlosses, vdiags = [], []
        with torch.no_grad():
            for xb, ib, mb in va_loader:
                xb, ib, mb = xb.to(device), ib.to(device), mb.to(device)
                l, zt, zx = cttp(xb, ib, mb)
                vlosses.append(float(l))
                vdiags.append(float((zt * zx).sum(-1).mean()))
        vl = float(np.mean(vlosses))
        if vl < best_val_cttp:
            best_val_cttp = vl
            best_diag = float(np.mean(vdiags))
            torch.save({"model": cttp.state_dict(), "vocab": vocab}, CKPT_DIR / "cttp_transport.pt")

    # 2. Attribute Evaluator
    tr_gt = extract_transport_targets(dict(np.load(DATA / "train_meta_gt.npz")))
    va_gt = extract_transport_targets(dict(np.load(DATA / "val_meta_gt.npz")))
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=40)
    tr_al = DataLoader(TensorDataset(tr_x, torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=64, shuffle=True)

    best_acc = 0.0
    best_a_stats = {}
    for ep in range(1, 41):
        attr.train()
        for xb, tb, rb in tr_al:
            xb, tb, rb = xb.to(device), tb.to(device), rb.to(device)
            out = attr(xb)
            loss = F.cross_entropy(out["seg_topo_logits"].view(-1, 9), tb.view(-1)) + F.cross_entropy(out["seg_reg_logits"].view(-1, 3), rb.view(-1))
            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            opt_a.step()
        sched_a.step()
        attr.eval()
        with torch.no_grad():
            vo = attr(va_x.to(device))
            t_acc = float((vo["seg_topo_logits"].argmax(-1).cpu().numpy() == va_gt["seg_topo"]).mean())
            r_acc = float((vo["seg_reg_logits"].argmax(-1).cpu().numpy() == va_gt["seg_reg"]).mean())
            score = 0.5 * (t_acc + r_acc)
            if score > best_acc:
                best_acc = score
                best_a_stats = {"val_seg_topo_acc": t_acc, "val_seg_reg_acc": r_acc}
                torch.save({"model": attr.state_dict()}, CKPT_DIR / "attr_eval_transport.pt")

    return {"cttp_val_loss": best_val_cttp, "cttp_val_diag_sim": best_diag, **best_a_stats}


@torch.no_grad()
def eval_arm(gen_x: np.ndarray, test_caps: list[str], test_gt: dict[str, np.ndarray], device: torch.device) -> dict:
    cttp_ckpt = torch.load(CKPT_DIR / "cttp_transport.pt", map_location=device, weights_only=False)
    vocab = cttp_ckpt["vocab"]
    cttp = SynthEXCTTP(vocab_size=len(vocab), emb_dim=128, hidden=128).to(device)
    cttp.load_state_dict(cttp_ckpt["model"])
    cttp.eval()

    attr_ckpt = torch.load(CKPT_DIR / "attr_eval_transport.pt", map_location=device, weights_only=False)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    attr.load_state_dict(attr_ckpt["model"])
    attr.eval()

    def _emb_ts(arr):
        xb = torch.from_numpy(arr.astype(np.float32)).to(device)
        return cttp.get_ts_embedding(xb).cpu().numpy()

    def _emb_txt(caps):
        ids, mask, _ = tokenize_text(caps, vocab=vocab)
        return cttp.get_text_embedding(torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device)).cpu().numpy()

    tr_x = np.load(DATA / "train_ts.npy")[:, :, 0]
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    ref_ts = _emb_ts(tr_x)
    ref_txt = _emb_txt(tr_caps)
    mu_fid, cov_fid = stats(ref_ts)
    mu_jf, cov_jf = stats(np.concatenate([ref_ts, ref_txt], axis=1))

    gen_ts = _emb_ts(gen_x)
    te_txt = _emb_txt(test_caps)
    gen_joint = np.concatenate([gen_ts, te_txt], axis=1)

    cttp_score = float(np.mean(np.sum(gen_ts * te_txt, axis=-1)) * 100.0)
    fid_score = frechet_distance(mu_fid, cov_fid, *stats(gen_ts))
    jftsd_score = frechet_distance(mu_jf, cov_jf, *stats(gen_joint))

    out = attr(torch.from_numpy(gen_x.astype(np.float32)).to(device))
    p_topo = out["seg_topo_logits"].argmax(-1).cpu().numpy()
    p_reg = out["seg_reg_logits"].argmax(-1).cpu().numpy()

    topo_ok = p_topo == test_gt["seg_topo"]
    reg_ok = p_reg == test_gt["seg_reg"]
    accr_all = float(0.5 * (topo_ok.mean() + reg_ok.mean()))

    ext_mask = test_gt["seg_reg"] == REGIME_EXT
    sub_mask = test_gt["seg_reg"] == REGIME_SUB
    none_mask = test_gt["seg_reg"] == REGIME_NONE

    return {
        "CTTP": cttp_score,
        "J-FTSD": jftsd_score,
        "FID": fid_score,
        "ACCR-All": accr_all,
        "ACCR-Seg": float(topo_ok.mean()),
        "ACCR-Regime": float(reg_ok.mean()),
        "Extreme-Hit": float(reg_ok[ext_mask].mean()) if np.any(ext_mask) else float("nan"),
        "Sub-Compliance": float(reg_ok[sub_mask].mean()) if np.any(sub_mask) else float("nan"),
        "False-Trigger-Rate": float((p_topo[none_mask] != 0).mean()) if np.any(none_mask) else float("nan"),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_train_stats = train_evaluators(device)
    print("Evaluator val stats:", json.dumps(eval_train_stats, indent=2))

    test_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    test_gt = extract_transport_targets(dict(np.load(DATA / "test_meta_gt.npz")))
    gt_x = np.load(DATA / "test_ts.npy")[:, :, 0]

    arms = {
        "GT (Oracle)": gt_x,
        "VerbalTS": np.load(ROOT / "outputs" / "transport_verbalts_host" / "gen_test.npy"),
        "V3.1 (t_lock=0)": np.load(OUT_EVAL / "no_lock" / "gen_test.npy"),
        "V3.1 (t_lock=4)": np.load(OUT_EVAL / "gen_test.npy"),
        "V3.1 (smooth_out)": np.load(OUT_EVAL / "smooth_out" / "gen_test.npy"),
    }

    res = {"evaluator_val": eval_train_stats, "test_metrics": {}}
    for name, arr in arms.items():
        res["test_metrics"][name] = eval_arm(arr, test_caps, test_gt, device)

    (OUT_EVAL / "e4gen_transport_cttp_accr.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
