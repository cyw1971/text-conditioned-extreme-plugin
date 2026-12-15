"""Run the unified single-stage LSIH-Seg3 paradigm on Transportation (morphological real dataset):
  - Frozen VerbalTS host (outputs/transport_verbalts_host/best.pt)
  - Qwen3-Embedding-0.6B token features for LSIH-Seg3 (zero regex!)
  - Single-stage unweighted end-to-end training (20 ep, lr=2.5e-4, no PosRefine, no l_sub_bnd)
  - Evaluate soft / thresh_0.35 / argmax (with smooth_out AND t_lock=4)
  - Full metrics matching outputs/transport_plugin_v31/tcep_bench_results.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wasserstein_distance
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_tcep_bench import acf_vec  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats  # noqa: E402
from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME, stft_1d  # noqa: E402
from run_pure_nonmorph_precip import encode_qwen  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin  # noqa: E402
from train_plugin import build_time_event_mask, cache_host_latents, compute_bin_std  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS  # noqa: E402

DATA = ROOT / "data" / "e4gen-transport"
CACHE = DATA / "qwen_cache"
HOST_CKPT = ROOT / "outputs" / "transport_verbalts_host" / "best.pt"
KERNEL_NPZ = ROOT / "outputs" / "transport_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "transport_lsih_unified"
RAW_THR = 0.097
RAW_SEV = 0.16


def add_transport_regime(meta: dict) -> dict:
    if "ev_regime" in meta:
        return meta
    valid = meta["ev_valid"]
    centers = meta["ev_center"]
    raw_ts = meta["raw_ts"]
    ev_reg = np.zeros_like(valid, dtype=np.int8)
    for i in range(len(valid)):
        for j in range(valid.shape[1]):
            if valid[i, j]:
                c = int(centers[i, j])
                ev_reg[i, j] = 2 if raw_ts[i, c] >= RAW_SEV else 1
    out = dict(meta)
    out["ev_regime"] = ev_reg
    return out


@torch.no_grad()
def sample_hybrid_lsih(
    host: SynthEXVerbalTS,
    plugin: LSIHExtremePlugin,
    caps: list[str],
    vocab: dict[str, int],
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    t_ca: int,
    device: torch.device,
    gain_mode: str = "thresh",
    tau_ext: float = 0.35,
    tau_sub: float = 0.35,
    lock_mode: str = "smooth_out",
    t_lock: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Closed-vocab VerbalTS host + Qwen3 zero-regex LSIH-Seg3 plugin."""
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    plugin.gain_mode = gain_mode
    plugin.tau_ext = float(tau_ext)
    plugin.tau_sub = float(tau_sub)
    ddim = host.generator.ddim
    ids, mask, _ = tokenize_text(caps, vocab=vocab)
    tp_single = torch.arange(128, dtype=torch.float32, device=device)

    gens = []
    for i in range(0, len(caps), 128):
        ib = torch.from_numpy(ids[i : i + 128]).to(device)
        mb = torch.from_numpy(mask[i : i + 128]).to(device)
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = ib.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(ib, mb)

        x = torch.randn((B, 1, 128), device=device)
        x_bg = None
        x0_prev = None
        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(x, pred_noise, t)[:, 0, :]

            if step <= t_ca:
                if x_bg is None:
                    x_bg = x.clone()
                pn_bg, _ = host.generator.predict_noise(x_bg, tp, attr_emb, t)
                x0_bg = ddim.predict_x0(x_bg, pn_bg, t)[:, 0, :]
                x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=True)

                txt_h = plugin.txt_adapter(qf.float())
                ip_pre = plugin.lsih(txt_h, ~qm)
                m_time = (ip_pre["frame_mask"].repeat_interleave(4, dim=1)[:, :128] * ip_pre["g_txt_prob"].view(B, 1)).clamp(0.0, 1.0)
                if lock_mode == "hard" and t_lock > 0 and step <= t_lock and x0_prev is not None:
                    x0_hat = (1.0 - m_time) * x0_bg + m_time * x0_prev

                out = plugin(x0_hat, t, qf, qm)
                x0_plugin = out["x0_tilde"]
                if lock_mode == "smooth_out" and x0_prev is not None:
                    lam_t = (ddim.one_minus_alpha_bar_sqrt[t] ** 2).view(B, 1)
                    x0_ev = lam_t * x0_plugin + (1.0 - lam_t) * x0_prev
                else:
                    x0_ev = x0_plugin
                x0_tilde = m_time * x0_ev + (1.0 - m_time) * x0_bg
                x0_prev = x0_tilde

                if step == 0:
                    x = x0_tilde.unsqueeze(1)
                    continue
                ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                x = ddim.reverse(x, eff_noise, t, noise, is_determin=True)
            else:
                x = ddim.reverse(x, pred_noise, t, noise, is_determin=True)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def eval_transport_physics(gen_norm: np.ndarray, gt_norm: np.ndarray, gt_raw: np.ndarray, meta_gt: dict, mu: float, sd: float) -> dict:
    gen_raw = gen_norm * sd + mu
    gt_max, gen_max = gt_raw.max(axis=1), gen_raw.max(axis=1)
    is_e_gt, is_e_gen = gt_max > RAW_THR, gen_max > RAW_THR
    is_s_gt, is_s_gen = gt_max >= RAW_SEV, gen_max >= RAW_SEV
    tp = np.sum(is_e_gt & is_e_gen)
    fp = np.sum((~is_e_gt) & is_e_gen)
    fn = np.sum(is_e_gt & (~is_e_gen))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    far = float(np.mean(is_e_gen[~is_e_gt])) if np.any(~is_e_gt) else 0.0
    sev_hit = float(np.mean(is_s_gen[is_s_gt])) if np.any(is_s_gt) else 0.0

    # Delta-Sev (severe mean peak - moderate mean peak)
    mod_m = is_e_gt & (~is_s_gt)
    delta_sev = float(gen_max[is_s_gt].mean() - gen_max[mod_m].mean()) if (is_s_gt.any() and mod_m.any()) else float("nan")

    has_ann = meta_gt["ev_valid"].sum(axis=1) > 0
    gt_arg, gen_arg = np.argmax(gt_raw, axis=1), np.argmax(gen_raw, axis=1)
    to_seg = lambda a: np.where(a < 42, 0, np.where(a < 85, 1, 2))
    seg_acc = float(np.mean(to_seg(gen_arg[has_ann]) == to_seg(gt_arg[has_ann])))
    loc_mae = float(np.mean(np.abs(gen_arg[has_ann] - gt_arg[has_ann])))
    amp_mae = float(np.mean(np.abs(gen_max[has_ann] - gt_max[has_ann])))

    gt_exc = gt_raw[gt_raw > RAW_THR] - RAW_THR
    gen_exc = gen_raw[gen_raw > RAW_THR] - RAW_THR
    pot_w1 = float(wasserstein_distance(gt_exc, gen_exc)) if len(gen_exc) > 0 else float("nan")
    acf_mae = float(np.mean(np.abs(acf_vec(gen_norm) - acf_vec(gt_norm))))
    return {
        "Ext-F1@0.097": float(f1),
        "Norm-FAR@0.097": far,
        "Sev-Hit@0.16": sev_hit,
        "Delta-Sev": delta_sev,
        "Seg-Acc": seg_acc,
        "Peak-Loc-MAE": loc_mae,
        "Peak-Amp-MAE": amp_mae,
        "POT-Tail-W1": pot_w1,
        "ACF-MAE": acf_mae,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta_raw = dict(np.load(DATA / "train_meta_gt.npz"))
    te_meta_raw = dict(np.load(DATA / "test_meta_gt.npz"))
    tr_meta = add_transport_regime(tr_meta_raw)
    te_meta = add_transport_regime(te_meta_raw)

    # 1. Cache Qwen3 token features (tiny dataset: 960 train + 240 test)
    qf_tr, qm_tr = encode_qwen(tr_caps, CACHE / "train.pt", device, max_len=48)
    qf_te, qm_te = encode_qwen(te_caps, CACHE / "test.pt", device, max_len=48)

    # 2. Load exact frozen VerbalTS host
    ckpt = torch.load(HOST_CKPT, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()
    tr_ids, tr_mask, _ = tokenize_text(tr_caps, vocab=vocab)
    te_ids, te_mask, _ = tokenize_text(te_caps, vocab=vocab)

    # 3. Cache host latents & train unified single-stage unweighted LSIH-Seg3 (20 ep)
    x0_hats, t_cache, idx_cache = cache_host_latents(host, np.transpose(tr_x, (0, 2, 1)), tr_ids, tr_mask, 20, 4, device)
    knpz = np.load(KERNEL_NPZ)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    print(f"LSIH-Seg3 on Transportation params: {sum(p.numel() for p in plugin.parameters() if p.requires_grad):,}", flush=True)

    plug_ckpt = OUT / "lsih_unified.pt"
    if plug_ckpt.is_file():
        print("Loading saved lsih_unified.pt...", flush=True)
        plugin.load_state_dict(torch.load(plug_ckpt, map_location=device, weights_only=False))
    else:
        opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
        loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
        tr_x_flat = tr_x[:, :, 0]
        for ep in range(1, 21):
            plugin.train()
            tot_l, int_l = [], []
            for xh_b, t_b, idx_b in loader:
                idx_np = idx_b.numpy()
                x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
                m_time = build_time_event_mask(tr_meta, idx_np, device)
                out = plugin(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
                tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
                l_int = lsih_intent_loss(out["intent_pred"], tgt)
                x0_tilde = out["x0_tilde"]
                l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
                m_diff = m_time[:, 1:] * m_time[:, :-1]
                l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
                b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
                has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
                l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
                S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
                Y_ev = out["Y_ev"]
                M_spec = out["intent_pred"]["frame_mask"].unsqueeze(1)
                denom = (M_spec.sum() * 15.0).clamp_min(1.0)
                l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom
                l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
                loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
                tot_l.append(float(loss.detach())); int_l.append(float(l_int.detach()))
            sched.step()
            if ep % 5 == 0 or ep == 1:
                print(f"[Transport LSIH-Unified] ep {ep:02d}/20 loss={np.mean(tot_l):.4f} l_intent={np.mean(int_l):.4f}", flush=True)
        torch.save(plugin.state_dict(), plug_ckpt)
    tr_x_flat = tr_x[:, :, 0]

    # 4. Train CTTP & AttrEvaluator (same config as eval_transport_cttp_accr.py)
    cttp_ids, cttp_mask, cttp_vocab = tokenize_text(tr_caps)
    te_c_ids, te_c_mask, _ = tokenize_text(te_caps, vocab=cttp_vocab)
    cttp = SynthEXCTTP(vocab_size=len(cttp_vocab), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    c_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x_flat), torch.from_numpy(cttp_ids), torch.from_numpy(cttp_mask)), batch_size=128, shuffle=True, drop_last=True)
    for _ in range(30):
        cttp.train()
        for xb, ib, mb in c_loader:
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt = extract_transport_targets(tr_meta_raw)
    te_gt = extract_transport_targets(te_meta_raw)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    a_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x_flat), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=128, shuffle=True)
    for _ in range(40):
        attr.train()
        for xb, tb, rb in a_loader:
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    @torch.no_grad()
    def _emb_ts(arr):
        return np.concatenate([cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(arr), 256)], axis=0)

    @torch.no_grad()
    def _emb_txt(ids, mask):
        return np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)

    ref_ts, ref_txt = _emb_ts(tr_x_flat), _emb_txt(cttp_ids, cttp_mask)
    mu_f, cov_f = stats(ref_ts)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    te_txt_emb = _emb_txt(te_c_ids, te_c_mask)

    def _eval(name, arr):
        g_ts = _emb_ts(arr)
        cttp_s = float(np.mean(np.sum(g_ts * te_txt_emb, axis=-1)) * 100.0)
        fid_s = frechet_distance(mu_f, cov_f, *stats(g_ts))
        jftsd_s = frechet_distance(mu_j, cov_j, *stats(np.concatenate([g_ts, te_txt_emb], axis=1)))
        with torch.no_grad():
            ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        gt_reg = te_gt["seg_reg"]
        accr_all = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == gt_reg).mean()))
        ext_hit = float((pr[gt_reg == 2] == 2).mean()) if (gt_reg == 2).any() else float("nan")
        sub_comp = float((pr[gt_reg == 1] == 1).mean()) if (gt_reg == 1).any() else float("nan")
        ftr = float((pr[gt_reg == 0] > 0).mean()) if (gt_reg == 0).any() else float("nan")
        phys = eval_transport_physics(arr, te_x, te_meta_raw["raw_ts"], te_meta_raw, mu, sd)
        d = {
            "CTTP": cttp_s, "J-FTSD": jftsd_s, "FID": fid_s,
            "ACCR-All": accr_all, "Extreme-Hit": ext_hit, "Sub-Comp": sub_comp, "FTR": ftr, **phys,
        }
        print(
            f"[Trans][{name}] CTTP={cttp_s:.2f} J-FTSD={jftsd_s:.3f} ACCR={accr_all:.4f} "
            f"Ext-Hit={ext_hit:.4f} Sub-Comp={sub_comp:.4f} FTR={ftr:.4f} "
            f"dSev={phys['Delta-Sev']:+.4f} Seg-Acc={phys['Seg-Acc']:.4f} Amp-MAE={phys['Peak-Amp-MAE']:.4f} "
            f"POT-W1={phys['POT-Tail-W1']:.4f} ACF={phys['ACF-MAE']:.4f}",
            flush=True,
        )
        return d

    # Load saved V0 generation for exact apples-to-apples comparison
    gen_v0 = np.load(ROOT / "outputs" / "transport_verbalts_host" / "gen_test.npy")
    if gen_v0.ndim == 3:
        gen_v0 = gen_v0[:, :, 0]
    results = {"V0 (VerbalTS)": _eval("V0 (VerbalTS)", gen_v0)}
    for lbl, kw in [
        ("LSIH_soft_smooth", {"gain_mode": "soft", "lock_mode": "smooth_out"}),
        ("LSIH_thresh0.35_smooth", {"gain_mode": "thresh", "tau_ext": 0.35, "tau_sub": 0.35, "lock_mode": "smooth_out"}),
        ("LSIH_thresh0.35_tlock4", {"gain_mode": "thresh", "tau_ext": 0.35, "tau_sub": 0.35, "lock_mode": "hard", "t_lock": 4}),
    ]:
        gen = sample_hybrid_lsih(host, plugin, te_caps, vocab, qf_te, qm_te, 20, device, seed=0, **kw)
        results[lbl] = _eval(lbl, gen)

    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
