"""End-to-end VerbalTS + SpecEX pipeline on data/grid-freq-16k (bipolar +/-0.150 Hz):
  1) Precompute Qwen3-Embedding-0.6B token caches (train / val / test)
  2) Train frozen VerbalTS-Qwen3 host
  3) Build bipolar k-Shape -> STFT complex prototype kernels (pos & neg)
  4) Train KernelFixLSIHPlugin (single-stage unweighted LSIH-Seg3 + l_topo)
  5) Tune strictly on val (1,500) and evaluate Host vs SpecEX once on test (1,000, seed=0)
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
if str(ROOT / "scripts" / "kernels") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "kernels"))
if str(ROOT / "scripts" / "train") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "train"))
if str(ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_spectral_kernels import HALF_T, HALF_W, HOP, compute_istft, compute_stft, kshape_numpy  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats  # noqa: E402
from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME, istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from run_pure_nonmorph_precip import encode_qwen  # noqa: E402
from run_traffic18k_pipeline import sample_qwen_kfix  # noqa: E402
from run_transport_lsih_unified import add_transport_regime  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_lsih_kernel_fix import KernelFixLSIHPlugin, compute_kernel_topo_loss  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_verbalts_host import build_configs  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "grid-freq-16k"
CACHE = DATA / "qwen_cache"
HOST_DIR = ROOT / "outputs" / "gridfreq16k_verbalts_host"
KERN_DIR = ROOT / "outputs" / "gridfreq16k_kernels"
OUT = ROOT / "outputs" / "gridfreq16k_kfix"


def build_bipolar_kernels(tr_meta: dict) -> Path:
    KERN_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = KERN_DIR / "unit_kernels_15x9.npz"
    if out_npz.is_file():
        print("Loaded cached Grid-Freq-16k kernels:", out_npz, flush=True)
        return out_npz
    r_gt = tr_meta["r_gt"]
    valid, centers, topos, pols = tr_meta["ev_valid"], tr_meta["ev_center"], tr_meta["ev_topology"], tr_meta["ev_polarity"]
    kr_list, ki_list, kt_list, kp_list = [], [], [], []
    for topo in (1, 2, 3, 4):
        for pol in (1, -1):
            patches = []
            for i in range(len(r_gt)):
                for j in range(valid.shape[1]):
                    if valid[i, j] and int(topos[i, j]) == topo and int(pols[i, j]) == pol:
                        c = int(centers[i, j])
                        if HALF_T <= c < 128 - HALF_T:
                            p = r_gt[i, c - HALF_T : c + HALF_T + 1].astype(np.float32)
                            mx = float(np.max(np.abs(p)))
                            if mx > 1e-4:
                                patches.append(p / mx)
            if not patches:
                continue
            X = np.stack(patches, axis=0)
            cents = kshape_numpy(X, k=min(2, len(X)), n_iter=20, seed=0)
            for cent in cents:
                padded = np.zeros(128, dtype=np.float32)
                padded[64 - HALF_T : 64 + HALF_T + 1] = cent
                Z = compute_stft(padded)
                cf = 64 // HOP
                patch_z = Z[2:, cf - HALF_W : cf + HALF_W + 1].copy()
                full_z = np.zeros_like(Z)
                full_z[2:, cf - HALF_W : cf + HALF_W + 1] = patch_z
                rec = compute_istft(full_z)
                pk = float(np.max(np.abs(rec))) + 1e-8
                patch_z = patch_z / pk
                kr_list.append(patch_z.real.astype(np.float32))
                ki_list.append(patch_z.imag.astype(np.float32))
                kt_list.append(topo)
                kp_list.append(pol)
    np.savez(
        out_npz,
        kernels_real=np.stack(kr_list),
        kernels_imag=np.stack(ki_list),
        topo=np.array(kt_list, dtype=np.int64),
        polarity=np.array(kp_list, dtype=np.int64),
    )
    print(f"Built {len(kt_list)} bipolar k-Shape->STFT kernels -> {out_npz}", flush=True)
    return out_npz


@torch.no_grad()
def sample_v0_qwen(host: SynthEXVerbalTSQwen, qf_all: torch.Tensor, qm_all: torch.Tensor, device: torch.device, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    ddim = host.generator.ddim
    tp_s = torch.arange(128, dtype=torch.float32, device=device)
    gens = []
    for i in range(0, len(qf_all), 128):
        qf = qf_all[i : i + 128].to(device); qm = qm_all[i : i + 128].to(device)
        B = qf.shape[0]; tp = tp_s.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(qf, qm)
        x = torch.randn((B, 1, 128), device=device)
        for step in range(host.generator.num_steps - 1, -1, -1):
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pn, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x = ddim.reverse(x, pn, t, torch.randn_like(x), is_determin=False)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def eval_bipolar_metrics(arr_norm, gt_norm, meta, gt_attr, cttp, attr, c_ids, c_m, mu, sd, thr, device):
    gen_raw = arr_norm * sd + mu
    gt_raw = gt_norm * sd + mu
    ext_pks, sub_pks, amp_errs = [], [], []
    seg_ok, seg_tot = 0, 0
    for i in range(len(arr_norm)):
        mx_g = float(np.max(np.abs(gen_raw[i])))
        mx_r = float(np.max(np.abs(gt_raw[i])))
        if meta["ev_valid"][i].any():
            amp_errs.append(abs(mx_g - mx_r))
            if int(np.argmax(np.abs(gen_raw[i]))) // 43 == int(np.argmax(np.abs(gt_raw[i]))) // 43:
                seg_ok += 1
            seg_tot += 1
            ext_pks.append(mx_g)
        else:
            sub_pks.append(mx_g)
    ext_hit = float(np.mean(np.array(ext_pks) >= thr)) if ext_pks else 0.0
    sub_comp = float(np.mean(np.array(sub_pks) < thr)) if sub_pks else 1.0
    dsev = float(np.mean(ext_pks) - np.mean(sub_pks)) if (ext_pks and sub_pks) else 0.0

    with torch.no_grad():
        gt_z = np.concatenate([cttp.get_ts_embedding(torch.from_numpy(gt_norm[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(gt_norm), 256)], axis=0)
        gen_z = np.concatenate([cttp.get_ts_embedding(torch.from_numpy(arr_norm[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(arr_norm), 256)], axis=0)
        txt_z = np.concatenate([cttp.get_text_embedding(torch.from_numpy(c_ids[i : i + 256]).to(device), torch.from_numpy(c_m[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(c_ids), 256)], axis=0)
        cttp_sc = float(np.mean(np.sum(gen_z * txt_z, axis=-1)) * 100.0)
        jftsd = frechet_distance(
            *stats(np.concatenate([gt_z, txt_z], axis=1)),
            *stats(np.concatenate([gen_z, txt_z], axis=1)),
        )
        ao = attr(torch.from_numpy(arr_norm).to(device))
        accr = float(np.mean((ao["seg_topo_logits"].argmax(-1).cpu().numpy() == gt_attr["seg_topo"]) & (ao["seg_reg_logits"].argmax(-1).cpu().numpy() == gt_attr["seg_reg"])))
    return {
        "Ext-Hit": ext_hit,
        "Sub-Comp": sub_comp,
        "Delta-Sev": dsev,
        "Seg-Acc": float(seg_ok / max(seg_tot, 1)),
        "Amp-MAE": float(np.mean(amp_errs)),
        "CTTP": cttp_sc,
        "J-FTSD": float(jftsd),
        "ACCR-All": accr,
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    HOST_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    va_x = np.load(DATA / "val_ts.npy").astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_transport_regime(dict(np.load(DATA / "train_meta_gt.npz")))
    va_meta = dict(np.load(DATA / "val_meta_gt.npz"))
    te_meta = dict(np.load(DATA / "test_meta_gt.npz"))

    # 1. Qwen cache
    qf_tr, qm_tr = encode_qwen(tr_caps, CACHE / "train.pt", device, max_len=48)
    qf_va, qm_va = encode_qwen(va_caps, CACHE / "val.pt", device, max_len=48)
    qf_te, qm_te = encode_qwen(te_caps, CACHE / "test.pt", device, max_len=48)

    # 2. VerbalTS Host
    host_pt = HOST_DIR / "best.pt"
    diff_cfg, cond_cfg = build_configs(str(device))
    torch.manual_seed(0)
    host = SynthEXVerbalTSQwen(diff_cfg, cond_cfg, qwen_dim=int(qf_tr.shape[-1])).to(device)
    if host_pt.is_file():
        host.load_state_dict(torch.load(host_pt, map_location=device, weights_only=False)["model"])
        print("Loaded cached Grid-Freq-16k host:", host_pt, flush=True)
    else:
        tr_loader = DataLoader(TensorDataset(torch.from_numpy(np.transpose(tr_x, (0, 2, 1))), qf_tr, qm_tr), batch_size=128, shuffle=True)
        va_loader = DataLoader(TensorDataset(torch.from_numpy(np.transpose(va_x, (0, 2, 1))), qf_va, qm_va), batch_size=128, shuffle=False)
        opt = torch.optim.AdamW(host.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        tp_s = torch.arange(128, dtype=torch.float32, device=device)
        best_v = float("inf")
        for ep in range(1, 51):
            host.train(); tl = []
            for xb, fb, mb in tr_loader:
                xb, fb, mb = xb.to(device), fb.to(device), mb.to(device)
                l = host.forward_loss(xb, tp_s.unsqueeze(0).expand(xb.shape[0], -1), fb, mb)
                opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(host.parameters(), 1.0); opt.step()
                tl.append(float(l.detach()))
            sched.step()
            host.eval(); vl = []
            with torch.no_grad():
                for xb, fb, mb in va_loader:
                    xb, fb, mb = xb.to(device), fb.to(device), mb.to(device)
                    vl.append(float(host.forward_loss(xb, tp_s.unsqueeze(0).expand(xb.shape[0], -1), fb, mb)))
            vm = float(np.mean(vl))
            if vm < best_v:
                best_v = vm
                torch.save({"model": host.state_dict(), "qwen_dim": int(qf_tr.shape[-1]), "diff_cfg": diff_cfg, "cond_cfg": cond_cfg}, host_pt)
            if ep % 10 == 0 or ep == 1:
                print(f"[GridFreq-Host] ep {ep:02d}/50 train={np.mean(tl):.4f} val={vm:.4f}", flush=True)
        host.load_state_dict(torch.load(host_pt, map_location=device, weights_only=False)["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    # 3. Bipolar Kernels
    kern_npz = build_bipolar_kernels(tr_meta)
    knpz = np.load(kern_npz)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    # 4. KernelFix Plugin
    plug_pt = OUT / "lsih_kfix.pt"
    torch.manual_seed(0)
    plugin = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    if plug_pt.is_file():
        plugin.load_state_dict(torch.load(plug_pt, map_location=device, weights_only=False))
        print("Loaded cached Grid-Freq-16k KernelFix:", plug_pt, flush=True)
    else:
        print("Caching frozen Grid-Freq-16k host latents...", flush=True)
        x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), qf_tr, qm_tr, 20, 1, device)
        opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
        loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
        tr_flat = tr_x[:, :, 0]
        for ep in range(1, 21):
            plugin.train(); tl = []
            for xh_b, t_b, idx_b in loader:
                idx_np = idx_b.numpy()
                x0_gt = torch.from_numpy(tr_flat[idx_np]).to(device)
                m_time = build_time_event_mask(tr_meta, idx_np, device)
                out = plugin(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
                tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
                l_int = lsih_intent_loss(out["intent_pred"], tgt)
                l_topo = compute_kernel_topo_loss(out["k_logits"], plugin.kernel_topo, tr_meta, idx_np, device)
                x0_tilde = out["x0_tilde"]
                l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
                m_diff = m_time[:, 1:] * m_time[:, :-1]
                l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
                b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
                has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
                l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
                S_gt_ev = stft_1d(x0_gt)[:, 2:, :]; Y_ev = out["Y_ev"]
                M_spec = out["intent_pred"]["frame_mask"].detach().unsqueeze(1)
                denom = (M_spec.sum() * 15.0).clamp_min(1.0)
                l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom
                l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
                loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int + 0.5 * l_topo
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
                tl.append(float(loss.detach()))
            sched.step()
            if ep % 5 == 0 or ep == 1:
                print(f"[GridFreq-KFix] ep {ep:02d}/20 loss={np.mean(tl):.4f}", flush=True)
        torch.save(plugin.state_dict(), plug_pt)

    # 5. Evaluators
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    va_ids, va_m, _ = tokenize_text(va_caps, vocab=c_v)
    te_ids, te_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(15):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=256, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt, va_gt, te_gt = extract_transport_targets(tr_meta), extract_transport_targets(va_meta), extract_transport_targets(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(18):
        attr.train()
        for xb, tb, rb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True):
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    # 6. Val selection -> Test evaluation
    v0_va = sample_v0_qwen(host, qf_va, qm_va, device, seed=0)
    r0_va = eval_bipolar_metrics(v0_va, va_x[:, :, 0], va_meta, va_gt, cttp, attr, va_ids, va_m, mu, sd, thr, device)
    best_cfg, best_sc = None, -1e9
    for tau in (0.25, 0.35):
        for tk in (0.25, 1.0):
            arr = sample_qwen_kfix(host, plugin, qf_va, qm_va, device, tau_ext=tau, t_ext=2, t_sub=1, sub_scale=1.0, temp_k=tk, t_ca=20, seed=0)
            r = eval_bipolar_metrics(arr, va_x[:, :, 0], va_meta, va_gt, cttp, attr, va_ids, va_m, mu, sd, thr, device)
            sc = (r["Ext-Hit"] - r0_va["Ext-Hit"]) + (r["ACCR-All"] - r0_va["ACCR-All"]) + (r["CTTP"] - r0_va["CTTP"]) / 20.0
            print(f"[VAL tau={tau} tk={tk}] Ext={r['Ext-Hit']:.3f} Sub={r['Sub-Comp']:.3f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)
            if sc > best_sc:
                best_sc = sc
                best_cfg = {"tau_ext": tau, "temp_k": tk}

    v0_te = sample_v0_qwen(host, qf_te, qm_te, device, seed=0)
    sp_te = sample_qwen_kfix(host, plugin, qf_te, qm_te, device, tau_ext=best_cfg["tau_ext"], t_ext=2, t_sub=1, sub_scale=1.0, temp_k=best_cfg["temp_k"], t_ca=20, seed=0)
    np.save(HOST_DIR / "gen_test.npy", v0_te)
    np.save(OUT / "gen_test_winner.npy", sp_te)

    r_host = eval_bipolar_metrics(v0_te, te_x[:, :, 0], te_meta, te_gt, cttp, attr, te_ids, te_m, mu, sd, thr, device)
    r_spec = eval_bipolar_metrics(sp_te, te_x[:, :, 0], te_meta, te_gt, cttp, attr, te_ids, te_m, mu, sd, thr, device)
    print("\n=== TEST Grid-Freq-16k (VerbalTS) ===", flush=True)
    print("Host  :", r_host, flush=True)
    print("SpecEX:", r_spec, flush=True)
    (OUT / "results.json").write_text(json.dumps({"winner_cfg": best_cfg, "test_host": r_host, "test_specex": r_spec}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
