"""Train & evaluate KernelFix (post-mix unit-peak renorm + l_topo) on BOTH real datasets:
  1) Transportation       (data/e4gen-transport, 960/240, thr=0.097)
  2) Precipitation (16k)  (data/trace-precip, 16000/1000, thr=2.0 mm/hr)

Also unifies Ext-Hit / Sub-Comp / Delta-Sev / Amp-MAE to be evaluated INSIDE the GT event
window [ts, te] (matching Synth-EX, eliminating global-max false hits).
Compares strictly at same-seed seed=0 (is_determin=True):
  - V0 (frozen host)
  - Old LSIH + diff_lock_4_1
  - KernelFix + diff_lock_4_1
  - KernelFix + diff_lock_4_0s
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
if str(ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_intensity_blending import sample_diff_lock  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats  # noqa: E402
from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME, stft_1d  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, encode_qwen  # noqa: E402
from run_transport_lsih_unified import add_transport_regime  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin  # noqa: E402
from train_lsih_kernel_fix import KernelFixLSIHPlugin, compute_kernel_topo_loss  # noqa: E402
from train_plugin import build_time_event_mask, cache_host_latents, compute_bin_std  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS  # noqa: E402

OUT = ROOT / "outputs" / "real_kernel_fix_v1"


def compute_window_extrinsic(arr_norm: np.ndarray, gt_raw: np.ndarray, meta: dict, mu: float, sd: float, thr: float) -> dict:
    """Window-aligned extrinsic metrics (matches Synth-EX: peak inside GT [ts, te], NOT global max)."""
    gen_raw = arr_norm * sd + mu
    ext_peaks, sub_peaks, amp_errs = [], [], []
    seg_ok, seg_tot = 0, 0
    for i in range(len(arr_norm)):
        has_ev = bool(meta["ev_valid"][i].any())
        if not has_ev:
            continue
        if int(np.argmax(gen_raw[i])) // 43 == int(np.argmax(gt_raw[i])) // 43:
            seg_ok += 1
        seg_tot += 1
        for j in range(meta["ev_valid"].shape[1]):
            if not meta["ev_valid"][i, j]:
                continue
            ts = max(0, int(meta["ev_ts"][i, j]))
            te = min(127, int(meta["ev_te"][i, j]))
            pk_g = float(np.max(gen_raw[i, ts : te + 1]))
            pk_r = float(np.max(gt_raw[i, ts : te + 1]))
            amp_errs.append(abs(pk_g - pk_r))
            if pk_r >= thr:
                ext_peaks.append(pk_g)
            else:
                sub_peaks.append(pk_g)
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


def train_and_eval_one(
    name: str,
    slug: str,
    data_dir: Path,
    q_cache_tr: Path,
    q_cache_te: Path,
    host_ckpt: Path,
    kernel_npz: Path,
    old_plug_ckpt: Path,
    extract_fn,
    add_reg_fn,
    device: torch.device,
    epochs: int = 20,
) -> dict:
    print(f"\n==================== {name} (KernelFix + window Ext-Hit, seed=0) ====================", flush=True)
    ds_out = OUT / slug
    ds_out.mkdir(parents=True, exist_ok=True)
    info = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
    tr_x = np.load(data_dir / "train_ts.npy").astype(np.float32)  # (N, 128, 1)
    tr_x_flat = tr_x[:, :, 0]
    te_x = np.load(data_dir / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(data_dir / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(data_dir / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_reg_fn(dict(np.load(data_dir / "train_meta_gt.npz")))
    te_meta = dict(np.load(data_dir / "test_meta_gt.npz"))
    gt_raw = te_meta["raw_ts"].astype(np.float32)

    qf_tr, qm_tr = encode_qwen(tr_caps, q_cache_tr, device, max_len=64)
    qf_te, qm_te = encode_qwen(te_caps, q_cache_te, device, max_len=64)

    ckpt = torch.load(host_ckpt, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()
    tr_ids, tr_mask, _ = tokenize_text(tr_caps, vocab=vocab)
    te_ids, te_mask, _ = tokenize_text(te_caps, vocab=vocab)

    knpz = np.load(kernel_npz)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    k_topo = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)

    # Load old plugin for direct apples-to-apples comparison
    old_plug = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    old_plug.load_state_dict(torch.load(old_plug_ckpt, map_location=device, weights_only=False))

    # Train new KernelFix plugin
    torch.manual_seed(0)
    kfix = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=k_topo, bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    draws = 2 if len(tr_x) < 2000 else 1
    print(f"Caching frozen host latents ({len(tr_x)} x {draws} draws, t<=20)...", flush=True)
    x0_hats, t_cache, idx_cache = cache_host_latents(host, np.transpose(tr_x, (0, 2, 1)), tr_ids, tr_mask, 20, draws, device)
    opt = torch.optim.AdamW(kfix.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=min(128, len(tr_x)), shuffle=True)

    for ep in range(1, epochs + 1):
        kfix.train()
        tot_l, tp_l = [], []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = kfix(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            l_topo = compute_kernel_topo_loss(out["k_logits"], kfix.kernel_topo, tr_meta, idx_np, device)
            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
            Y_ev = out["Y_ev"]
            M_spec = out["intent_pred"]["frame_mask"].detach().unsqueeze(1)
            denom = (M_spec.sum() * 15.0).clamp_min(1.0)
            l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int + 0.5 * l_topo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(kfix.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
            tp_l.append(float(l_topo.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"  [{slug}-KFix] ep {ep:02d}/{epochs} loss={np.mean(tot_l):.4f} l_topo={np.mean(tp_l):.4f}", flush=True)
    torch.save(kfix.state_dict(), ds_out / "lsih_kfix.pt")

    # Evaluators (same seed=0)
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    c_ep = 20 if len(tr_x) < 2000 else 15
    for _ in range(c_ep):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x_flat), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=min(256, len(tr_x)), shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt, te_gt = extract_fn(tr_meta), extract_fn(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    a_ep = 22 if len(tr_x) < 2000 else 18
    for _ in range(a_ep):
        attr.train()
        for xb, tb, rb in DataLoader(TensorDataset(torch.from_numpy(tr_x_flat), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=min(256, len(tr_x)), shuffle=True):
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

    ref_ts, ref_txt = _ets(tr_x_flat), _etxt(c_ids, c_m)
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
        ex = compute_window_extrinsic(arr, gt_raw, te_meta, mu, sd, thr)
        return {
            "axis1_intrinsic": {"ACF-MAE": acf_m, "FID": fid},
            "axis2_extrinsic": ex,
            "axis3_alignment": {"CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr},
        }

    out = {}
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    configs = [
        ("V0", None, None),
        ("old_4_1", old_plug, "diff_lock_4_1"),
        ("kfix_4_1", kfix, "diff_lock_4_1"),
        ("kfix_4_0s", kfix, "diff_lock_4_0s"),
    ]
    for lbl, plug_m, mode in configs:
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
            arr = sample_diff_lock(host, plug_m, qf_te, qm_te, 20, device, mode=mode, host_is_qwen=False, caps=te_caps, vocab=vocab, seed=0, is_determin=True)
        r = _eval(arr)
        out[lbl] = r
        a1, a2, a3 = r["axis1_intrinsic"], r["axis2_extrinsic"], r["axis3_alignment"]
        print(
            f"  [{lbl:12s}] I:(ACF={a1['ACF-MAE']:.4f} FID={a1['FID']:.3f}) | "
            f"II:(ExtW={a2['Ext-Hit']:.3f} SubW={a2['Sub-Comp']:.3f} dSev={a2['Delta-Sev']:+.4f} Seg={a2['Seg-Acc']:.3f} Amp={a2['Amp-MAE']:.4f}) | "
            f"III:(CTTP={a3['CTTP']:.2f} J={a3['J-FTSD']:.3f} ACCR={a3['ACCR-All']:.4f})",
            flush=True,
        )
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    res["transportation"] = train_and_eval_one(
        "TRANSPORTATION", "transportation",
        ROOT / "data/e4gen-transport",
        ROOT / "data/e4gen-transport/qwen_cache/train.pt",
        ROOT / "data/e4gen-transport/qwen_cache/test.pt",
        ROOT / "outputs/transport_verbalts_host/best.pt",
        ROOT / "outputs/transport_kernels/unit_kernels_15x9.npz",
        ROOT / "outputs/transport_lsih_unified/lsih_unified.pt",
        extract_transport_targets,
        add_transport_regime,
        device,
        epochs=20,
    )
    res["precipitation_16k"] = train_and_eval_one(
        "PRECIPITATION (16K)", "precipitation_16k",
        ROOT / "data/trace-precip",
        ROOT / "data/trace-precip/qwen_cache_aug/train16k.pt",
        ROOT / "data/trace-precip/qwen_cache_aug/test1k.pt",
        ROOT / "outputs/trace_verbalts_host/best.pt",
        ROOT / "outputs/trace_kernels/unit_kernels_15x9.npz",
        ROOT / "outputs/precip_aug_lsih_unified/lsih_seg3_aug.pt",
        extract_trace_targets,
        add_ev_regime_to_meta,
        device,
        epochs=20,
    )
    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
