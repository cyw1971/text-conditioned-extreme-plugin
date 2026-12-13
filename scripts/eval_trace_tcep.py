"""Run full TCEP-Bench (CTTP, J-FTSD, ACCR-All + EVT/TSTR extreme metrics) on TRACE-Precip."""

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
sys.path.insert(0, str(ROOT / "scripts"))

from eval_tcep_bench import eval_tcep_arm  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, frechet_distance, stats  # noqa: E402
from synthex.eval_models import SynthEXCTTP, encode_seg_class, tokenize_text  # noqa: E402
from synthex.generator import REGIME_EXT, REGIME_NONE, REGIME_SUB  # noqa: E402

DATA = ROOT / "data" / "trace-precip"
CKPT_DIR = ROOT / "checkpoints" / "evaluators_trace"
OUT_EVAL = ROOT / "outputs" / "trace_plugin_v31"


def extract_trace_targets(meta: dict[str, np.ndarray], raw_sev: float = 8.0) -> dict[str, np.ndarray]:
    n = meta["ev_valid"].shape[0]
    seg_topo = np.zeros((n, 3), dtype=np.int64)
    seg_reg = np.zeros((n, 3), dtype=np.int64)
    valid = meta["ev_valid"]
    centers = meta["ev_center"]
    topos = meta["ev_topology"]
    pols = meta["ev_polarity"]
    raw_ts = meta["raw_ts"]
    for i in range(n):
        for j in range(valid.shape[1]):
            if not valid[i, j]:
                continue
            c = int(centers[i, j])
            seg = 0 if c < 42 else (1 if c < 85 else 2)
            seg_topo[i, seg] = encode_seg_class(int(topos[i, j]), int(pols[i, j]))
            seg_reg[i, seg] = REGIME_EXT if raw_ts[i, c] >= raw_sev else REGIME_SUB
    return {"seg_topo": seg_topo, "seg_reg": seg_reg}


def train_trace_evaluators(device: torch.device) -> dict:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tr_x = torch.from_numpy(np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32))
    va_x = torch.from_numpy(np.load(DATA / "val_ts.npy")[:, :, 0].astype(np.float32))
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]

    tr_ids, tr_mask, vocab = tokenize_text(tr_caps)
    va_ids, va_mask, _ = tokenize_text(va_caps, vocab=vocab)

    cttp = SynthEXCTTP(vocab_size=len(vocab), emb_dim=128, hidden=128).to(device)
    opt = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    tr_loader = DataLoader(TensorDataset(tr_x, torch.from_numpy(tr_ids), torch.from_numpy(tr_mask)), batch_size=256, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(va_x, torch.from_numpy(va_ids), torch.from_numpy(va_mask)), batch_size=256, shuffle=False)

    best_val_cttp, best_diag = float("inf"), 0.0
    for _ in range(20):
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
            torch.save({"model": cttp.state_dict(), "vocab": vocab}, CKPT_DIR / "cttp_trace.pt")

    tr_gt = extract_trace_targets(dict(np.load(DATA / "train_meta_gt.npz")))
    va_gt = extract_trace_targets(dict(np.load(DATA / "val_meta_gt.npz")))
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=25)
    tr_al = DataLoader(TensorDataset(tr_x, torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True)

    best_acc, best_a = 0.0, {}
    for _ in range(25):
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
            ta = float((vo["seg_topo_logits"].argmax(-1).cpu().numpy() == va_gt["seg_topo"]).mean())
            ra = float((vo["seg_reg_logits"].argmax(-1).cpu().numpy() == va_gt["seg_reg"]).mean())
            if 0.5 * (ta + ra) > best_acc:
                best_acc = 0.5 * (ta + ra)
                best_a = {"val_seg_topo_acc": ta, "val_seg_reg_acc": ra}
                torch.save({"model": attr.state_dict()}, CKPT_DIR / "attr_eval_trace.pt")
    return {"cttp_val_diag_sim": best_diag, **best_a}


@torch.no_grad()
def eval_cttp_accr_arm(gen_x: np.ndarray, test_caps: list[str], test_gt: dict, device: torch.device) -> dict:
    cttp_ckpt = torch.load(CKPT_DIR / "cttp_trace.pt", map_location=device, weights_only=False)
    vocab = cttp_ckpt["vocab"]
    cttp = SynthEXCTTP(vocab_size=len(vocab), emb_dim=128, hidden=128).to(device)
    cttp.load_state_dict(cttp_ckpt["model"])
    cttp.eval()

    attr_ckpt = torch.load(CKPT_DIR / "attr_eval_trace.pt", map_location=device, weights_only=False)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    attr.load_state_dict(attr_ckpt["model"])
    attr.eval()

    def _emb_ts(arr):
        out = []
        for i in range(0, len(arr), 256):
            out.append(cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy())
        return np.concatenate(out, axis=0)

    def _emb_txt(caps):
        ids, mask, _ = tokenize_text(caps, vocab=vocab)
        out = []
        for i in range(0, len(caps), 256):
            out.append(cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy())
        return np.concatenate(out, axis=0)

    tr_x = np.load(DATA / "train_ts.npy")[:, :, 0]
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    ref_ts, ref_txt = _emb_ts(tr_x), _emb_txt(tr_caps)
    mu_jf, cov_jf = stats(np.concatenate([ref_ts, ref_txt], axis=1))

    gen_ts, te_txt = _emb_ts(gen_x), _emb_txt(test_caps)
    cttp_score = float(np.mean(np.sum(gen_ts * te_txt, axis=-1)) * 100.0)
    jftsd_score = frechet_distance(mu_jf, cov_jf, *stats(np.concatenate([gen_ts, te_txt], axis=1)))

    out = attr(torch.from_numpy(gen_x.astype(np.float32)).to(device))
    p_topo = out["seg_topo_logits"].argmax(-1).cpu().numpy()
    p_reg = out["seg_reg_logits"].argmax(-1).cpu().numpy()
    accr_all = float(0.5 * ((p_topo == test_gt["seg_topo"]).mean() + (p_reg == test_gt["seg_reg"]).mean()))
    return {"CTTP": cttp_score, "J-FTSD": jftsd_score, "ACCR-All": accr_all}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev_stats = train_trace_evaluators(device)
    print("TRACE Evaluator val:", json.dumps(ev_stats, indent=2))

    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(meta_info["mu"]), float(meta_info["sd"]), float(meta_info["raw_threshold"])
    gt_norm = np.load(DATA / "test_ts.npy")[:, :, 0]
    meta_gt = dict(np.load(DATA / "test_meta_gt.npz"))
    gt_raw = meta_gt["raw_ts"]
    caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    test_gt = extract_trace_targets(meta_gt)

    arms = {
        "GT (Oracle)": gt_norm,
        "VerbalTS": np.load(ROOT / "outputs" / "trace_verbalts_host" / "gen_test.npy"),
        "V3.1 (t_lock=0)": np.load(OUT_EVAL / "no_lock" / "gen_test.npy"),
        "V3.1 (t_lock=4)": np.load(OUT_EVAL / "gen_test.npy"),
        "V3.1 (smooth_out)": np.load(OUT_EVAL / "smooth_out" / "gen_test.npy"),
    }

    results = {}
    for name, arr in arms.items():
        ca = eval_cttp_accr_arm(arr, caps, test_gt, device)
        row = eval_tcep_arm(name, arr, gt_norm, gt_raw, caps, meta_gt, mu, sd, thr, ca, device)
        results[name] = row

    (OUT_EVAL / "trace_tcep_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
