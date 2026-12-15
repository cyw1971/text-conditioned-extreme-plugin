"""Run TCEP-Bench v1.0 (NO LF-Drift / Bg-Drift / FTR / POT-Tail-W1) on both real datasets:
  1) Transportation       (data/e4gen-transport, 960/240, thr=0.097)
  2) Precipitation (16k)  (data/trace-precip, 16000/1000, thr=2.0 mm/hr)

Compares V0 vs unified LSIH-Seg3 + thresh_0.35 with:
  - diff_lock_4_1
  - diff_lock_4_0s
at strict same-seed seed=0 (is_determin=True, matching both real hosts' sample_ddim).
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "archive") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "archive"))
if str(ROOT / "scripts" / "train") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "train"))
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_intensity_blending import sample_diff_lock  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, encode_qwen  # noqa: E402
from run_transport_lsih_unified import add_transport_regime  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin  # noqa: E402
from train_plugin import compute_bin_std  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS  # noqa: E402

OUT = ROOT / "outputs" / "tcep_bench_v1"


def compute_real_extrinsic(arr_norm: np.ndarray, gt_raw: np.ndarray, meta: dict, mu: float, sd: float, thr: float) -> dict:
    gen_raw = arr_norm * sd + mu
    ext_peaks, sub_peaks, amp_errs = [], [], []
    seg_ok, seg_tot = 0, 0
    for i in range(len(arr_norm)):
        mx_g = float(np.max(gen_raw[i]))
        mx_r = float(np.max(gt_raw[i]))
        has_ev = bool(meta["ev_valid"][i].any())
        if not has_ev:
            continue
        amp_errs.append(abs(mx_g - mx_r))
        # Segment of max peak
        if int(np.argmax(gen_raw[i])) // 43 == int(np.argmax(gt_raw[i])) // 43:
            seg_ok += 1
        seg_tot += 1
        if mx_r >= thr:
            ext_peaks.append(mx_g)
        else:
            sub_peaks.append(mx_g)
    # Also handle sub_peaks from non-extreme events if all annotated are >= thr
    if not sub_peaks:
        for i in range(len(arr_norm)):
            if not bool(meta["ev_valid"][i].any()):
                sub_peaks.append(float(np.max(gen_raw[i])))
    ext_hit = float(np.mean(np.array(ext_peaks) >= thr)) if ext_peaks else float("nan")
    sub_comp = float(np.mean(np.array(sub_peaks) < thr)) if sub_peaks else float("nan")
    dsev = float(np.mean(ext_peaks) - np.mean(sub_peaks)) if (ext_peaks and sub_peaks) else float("nan")
    return {
        "Ext-Hit": ext_hit,
        "Sub-Comp": sub_comp,
        "Delta-Sev": dsev,
        "Seg-Acc": float(seg_ok / max(seg_tot, 1)),
        "Amp-MAE": float(np.mean(amp_errs)) if amp_errs else float("nan"),
    }


def eval_real_dataset(
    name: str,
    data_dir: Path,
    q_cache_tr: Path,
    q_cache_te: Path,
    host_ckpt: Path,
    kernel_npz: Path,
    plug_ckpt: Path,
    extract_fn,
    add_reg_fn,
    device: torch.device,
) -> dict:
    print(f"\n==================== {name} (TCEP-Bench v1.0, seed=0) ====================", flush=True)
    info = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
    tr_x = np.load(data_dir / "train_ts.npy")[:, :, 0].astype(np.float32)
    te_x = np.load(data_dir / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(data_dir / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(data_dir / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_reg_fn(dict(np.load(data_dir / "train_meta_gt.npz")))
    te_meta = dict(np.load(data_dir / "test_meta_gt.npz"))
    gt_raw = te_meta["raw_ts"].astype(np.float32)

    qf_te, qm_te = encode_qwen(te_caps, q_cache_te, device, max_len=64)

    ckpt = torch.load(host_ckpt, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    host.eval()
    te_ids, te_mask, _ = tokenize_text(te_caps, vocab=vocab)

    knpz = np.load(kernel_npz)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(plug_ckpt, map_location=device, weights_only=False))

    # Train lightweight CTTP + AttrEvaluator (same protocol as earlier scripts)
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    c_ep = 20 if len(tr_x) < 2000 else 15
    for _ in range(c_ep):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=min(256, len(tr_x)), shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt, te_gt = extract_fn(tr_meta), extract_fn(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    a_ep = 22 if len(tr_x) < 2000 else 18
    for _ in range(a_ep):
        attr.train()
        for xb, tb, rb in DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=min(256, len(tr_x)), shuffle=True):
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    @torch.no_grad()
    def _ets(arr):
        return np.concatenate([cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(arr), 256)], axis=0)

    @torch.no_grad()
    def _etxt(ids, mask):
        return np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)

    ref_ts, ref_txt = _ets(tr_x), _etxt(c_ids, c_m)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    mu_t, cov_t = stats(ref_ts)
    te_txt = _etxt(te_c_ids, te_c_m)

    def _eval(arr: np.ndarray) -> dict:
        gts = _ets(arr)
        fid = frechet_distance(mu_t, cov_t, *stats(gts))
        jftsd = frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, te_txt], axis=1)))
        cttp_s = float(np.mean(np.sum(gts * te_txt, axis=-1)) * 100.0)
        with torch.no_grad():
            ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        accr = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == te_gt["seg_reg"]).mean()))
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x))))
        ex = compute_real_extrinsic(arr, gt_raw, te_meta, mu, sd, thr)
        return {
            "axis1_intrinsic": {"ACF-MAE": acf_m, "FID": fid},
            "axis2_extrinsic": ex,
            "axis3_alignment": {"CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr},
        }

    out = {}
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    for lbl, mode in [("V0", None), ("diff_lock_4_1", "diff_lock_4_1"), ("diff_lock_4_0s", "diff_lock_4_0s")]:
        if mode is None:
            torch.manual_seed(0)
            vs = []
            with torch.no_grad():
                for i in range(0, len(te_caps), 128):
                    ib = torch.from_numpy(te_ids[i : i + 128]).to(device)
                    mb = torch.from_numpy(te_mask[i : i + 128]).to(device)
                    vs.append(host.sample_ddim((ib.shape[0], 1, 128), tp_single.unsqueeze(0).expand(ib.shape[0], -1), ib, mb)[:, 0, :].cpu().numpy())
            arr = np.concatenate(vs, axis=0)
        else:
            arr = sample_diff_lock(host, plugin, qf_te, qm_te, 20, device, mode=mode, host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0, is_determin=True)
        r = _eval(arr)
        out[lbl] = r
        a1, a2, a3 = r["axis1_intrinsic"], r["axis2_extrinsic"], r["axis3_alignment"]
        print(
            f"  [{lbl:15s}] I:(ACF={a1['ACF-MAE']:.4f} FID={a1['FID']:.3f}) | "
            f"II:(Ext={a2['Ext-Hit']:.3f} Sub={a2['Sub-Comp']:.3f} dSev={a2['Delta-Sev']:+.4f} Seg={a2['Seg-Acc']:.3f} Amp={a2['Amp-MAE']:.4f}) | "
            f"III:(CTTP={a3['CTTP']:.2f} J={a3['J-FTSD']:.3f} ACCR={a3['ACCR-All']:.4f})",
            flush=True,
        )
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    res["transportation"] = eval_real_dataset(
        "TRANSPORTATION",
        ROOT / "data/e4gen-transport",
        ROOT / "data/e4gen-transport/qwen_cache/train.pt",
        ROOT / "data/e4gen-transport/qwen_cache/test.pt",
        ROOT / "outputs/transport_verbalts_host/best.pt",
        ROOT / "outputs/transport_kernels/unit_kernels_15x9.npz",
        ROOT / "outputs/transport_lsih_unified/lsih_unified.pt",
        extract_transport_targets,
        add_transport_regime,
        device,
    )
    res["precipitation_16k"] = eval_real_dataset(
        "PRECIPITATION (16K)",
        ROOT / "data/trace-precip",
        ROOT / "data/trace-precip/qwen_cache_aug/train16k.pt",
        ROOT / "data/trace-precip/qwen_cache_aug/test1k.pt",
        ROOT / "outputs/trace_verbalts_host/best.pt",
        ROOT / "outputs/trace_kernels/unit_kernels_15x9.npz",
        ROOT / "outputs/precip_aug_lsih_unified/lsih_seg3_aug.pt",
        extract_trace_targets,
        add_ev_regime_to_meta,
        device,
    )
    (OUT / "real_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'real_results.json'}", flush=True)


if __name__ == "__main__":
    main()
