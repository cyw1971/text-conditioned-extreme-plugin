"""Clean single-factor ablation of LSIH v2:
  KEEP  : 2-stage class-weighted Focal LSIH pretraining + lower Stage-2 LR (0.2x)
  REMOVE: PosRefine (use_pos_refine=False, l_pos=0) and l_sub_bnd=0

Tests directly whether isolating the high-recall LSIH v2 (ext recall 0.842 / 0.718)
from the conservative amplitude/position regularizers recovers BOTH high Extreme-Hit AND high ACCR-All.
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

ROOT = Path(__file__).resolve().parents[1]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, frechet_distance, stats  # noqa: E402
from plugin.lsih import build_lsih_targets  # noqa: E402
from plugin.stft_utils import N_FRAME, stft_1d  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, eval_physics, strip_appended_cues  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_lsih_v2_ablation import (  # noqa: E402
    LSIHExtremePluginV2,
    balanced_intent_loss,
    pretrain_lsih,
    print_recall_summary,
    sample_lsih_v2,
)
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_verbalts_host import build_configs  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

CKPT_ROOT = ROOT / "outputs" / "lsih_gain_sharpening"
OUT = ROOT / "outputs" / "lsih_v2_nopos"


def run_precip(device: torch.device, device_str: str) -> dict:
    print("\n================ PRECIP-PURE: LSIH v2 (w/o PosRefine & l_sub_bnd) ================", flush=True)
    DATA = ROOT / "data" / "trace-precip"
    CACHE = DATA / "qwen_cache_pure"
    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])

    tr_caps = strip_appended_cues([str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)[:6000]])
    te_caps = strip_appended_cues([str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)])
    tr_x = np.load(DATA / "train_ts.npy")[:6000].astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_meta_raw = {k: v[:6000] for k, v in np.load(DATA / "train_meta_gt.npz").items()}
    te_meta_raw = dict(np.load(DATA / "test_meta_gt.npz"))
    tr_meta = add_ev_regime_to_meta(tr_meta_raw)
    te_meta = add_ev_regime_to_meta(te_meta_raw)

    q_tr = torch.load(CACHE / "train6k.pt", map_location="cpu", weights_only=False)
    q_te = torch.load(CACHE / "test1k.pt", map_location="cpu", weights_only=False)
    qf_tr, qm_tr = q_tr["feats"], q_tr["masks"]
    qf_te, qm_te = q_te["feats"], q_te["masks"]

    diff_cfg, cond_cfg = build_configs(device_str)
    host = SynthEXVerbalTSQwen(diff_cfg, cond_cfg, qwen_dim=1024)
    host.load_state_dict(torch.load(CKPT_ROOT / "precip_pure" / "host.pt", map_location=device, weights_only=False))
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    torch.manual_seed(0)
    tr_ids, tr_mask, vocab = tokenize_text(tr_caps)
    te_ids, te_mask, _ = tokenize_text(te_caps, vocab=vocab)
    cttp = SynthEXCTTP(vocab_size=len(vocab), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    c_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_ids), torch.from_numpy(tr_mask)), batch_size=256, shuffle=True, drop_last=True)
    for _ in range(18):
        cttp.train()
        for xb, ib, mb in c_loader:
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt = extract_trace_targets(tr_meta_raw)
    te_gt = extract_trace_targets(te_meta_raw)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    a_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True)
    for _ in range(20):
        attr.train()
        for xb, tb, rb in a_loader:
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    knpz = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    torch.manual_seed(0)
    plugin = LSIHExtremePluginV2(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
        use_pos_refine=False,
    ).to(device)

    reg_weights = torch.tensor([1.0, 2.2, 4.5], device=device)
    pretrain_lsih(plugin, qf_tr, qm_tr, tr_meta, reg_weights, pos_weight_act=2.5, device=device, epochs=25, label="Precip-NoPos")
    print_recall_summary(plugin, qf_te, qm_te, te_meta, len(te_x), device, "Precip-NoPos Stage1")

    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), qf_tr, qm_tr, 20, 2, device)
    lsih_ids = set(id(p) for p in list(plugin.txt_adapter.parameters()) + list(plugin.lsih.parameters()))
    opt_p = torch.optim.AdamW([
        {"params": [p for p in plugin.parameters() if id(p) not in lsih_ids], "lr": 2.5e-4},
        {"params": [p for p in plugin.parameters() if id(p) in lsih_ids], "lr": 5e-5},
    ], weight_decay=1e-4)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=20)
    p_loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    tr_x_flat = tr_x[:, :, 0]

    for ep in range(1, 21):
        plugin.train()
        tot_l = []
        for xh_b, t_b, idx_b in p_loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = balanced_intent_loss(out["intent_pred"], tgt, reg_weights, pos_weight_act=2.5)
            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            # NO l_pos and NO l_sub_bnd!
            loss = l_wav + 0.5 * l_ext_pk + 0.5 * l_bg + 0.5 * l_int
            opt_p.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt_p.step()
            tot_l.append(float(loss.detach()))
        sched_p.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Precip-NoPos Stage2] ep {ep:02d}/20 loss={np.mean(tot_l):.4f}", flush=True)
    print_recall_summary(plugin, qf_te, qm_te, te_meta, len(te_x), device, "Precip-NoPos Stage2")

    ds_out = OUT / "precip_pure"
    ds_out.mkdir(parents=True, exist_ok=True)
    torch.save(plugin.state_dict(), ds_out / "lsih_v2_nopos.pt")

    @torch.no_grad()
    def _emb_ts(arr):
        return np.concatenate([cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(arr), 256)], axis=0)

    @torch.no_grad()
    def _emb_txt(ids, mask):
        return np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)

    ref_ts, ref_txt = _emb_ts(tr_x[:, :, 0]), _emb_txt(tr_ids, tr_mask)
    mu_f, cov_f = stats(ref_ts)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    te_txt_emb = _emb_txt(te_ids, te_mask)

    res = {}
    for lbl, kw in [
        ("nopos_soft", {"gain_mode": "soft"}),
        ("nopos_thresh0.35", {"gain_mode": "thresh", "tau_ext": 0.35, "tau_sub": 0.35}),
        ("nopos_argmax", {"gain_mode": "argmax"}),
    ]:
        arr = sample_lsih_v2(host, plugin, qf_te, qm_te, 20, device, seed=0, **kw)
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
        ext_hit = float((pr[gt_reg == 2] == 2).mean())
        sub_comp = float((pr[gt_reg == 1] == 1).mean())
        ftr = float((pr[gt_reg == 0] > 0).mean())
        phys = eval_physics(arr, te_meta["raw_ts"], te_meta, mu, sd)
        res[lbl] = {
            "CTTP": cttp_s, "J-FTSD": jftsd_s, "FID": fid_s,
            "ACCR-All": accr_all, "Extreme-Hit": ext_hit, "Sub-Compliance": sub_comp, "FTR": ftr, **phys,
        }
        print(
            f"[Precip-NoPos][{lbl}] CTTP={cttp_s:.2f} J-FTSD={jftsd_s:.3f} FID={fid_s:.3f} "
            f"ACCR={accr_all:.4f} Ext-Hit={ext_hit:.4f} Sub-Comp={sub_comp:.4f} FTR={ftr:.4f} "
            f"Seg-Acc={phys['Seg-Acc']:.4f} Amp-MAE={phys['Peak-Amp-MAE']:.2f} POT-W1={phys['POT-Tail-W1']:.3f}",
            flush=True,
        )
    (ds_out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_synthex(device: torch.device) -> dict:
    print("\n================ SYNTH-EX: LSIH v2 (w/o PosRefine & l_sub_bnd) ================", flush=True)
    DATA = ROOT / "data" / "synth-ex"
    QWEN_CACHE = DATA / "qwen_cache"
    ckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    tr_x_1c = np.transpose(tr_x, (0, 2, 1))
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    te_caps = [str(c) for c in np.load(DATA / "test_id_text_caps.npy", allow_pickle=True)]
    te_meta = dict(np.load(DATA / "test_id_meta_gt.npz"))
    q_te = torch.load(QWEN_CACHE / "test_id.pt", map_location="cpu", weights_only=False)
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    torch.manual_seed(0)
    plugin = LSIHExtremePluginV2(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
        use_pos_refine=False,
    ).to(device)

    reg_weights = torch.tensor([1.0, 1.3, 2.5], device=device)
    pretrain_lsih(plugin, q_tr["feats"], q_tr["masks"], tr_meta, reg_weights, pos_weight_act=1.3, device=device, epochs=20, label="Synth-EX-NoPos")

    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, tr_x_1c, q_tr["feats"], q_tr["masks"], 20, 1, device)
    lsih_ids = set(id(p) for p in list(plugin.txt_adapter.parameters()) + list(plugin.lsih.parameters()))
    opt = torch.optim.AdamW([
        {"params": [p for p in plugin.parameters() if id(p) not in lsih_ids], "lr": 2.5e-4},
        {"params": [p for p in plugin.parameters() if id(p) in lsih_ids], "lr": 5e-5},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    tr_x_flat = tr_x[:, :, 0]

    for ep in range(1, 21):
        plugin.train()
        tot_l = []
        for xh_b, t_b, idx_b in loader:
            xh_b, t_b = xh_b.to(device), t_b.to(device)
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b, t_b, q_tr["feats"][idx_np].to(device), q_tr["masks"][idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = balanced_intent_loss(out["intent_pred"], tgt, reg_weights, pos_weight_act=1.3)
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
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            # NO l_pos and NO l_sub_bnd!
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
            tot_l.append(float(loss.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Synth-EX-NoPos Stage2] ep {ep:02d}/20 loss={np.mean(tot_l):.4f}", flush=True)
    print_recall_summary(plugin, q_te["feats"], q_te["masks"], te_meta, len(te_caps), device, "Synth-EX-NoPos Stage2")

    ds_out = OUT / "synthex"
    ds_out.mkdir(parents=True, exist_ok=True)
    torch.save(plugin.state_dict(), ds_out / "lsih_v2_nopos.pt")

    res = {}
    for lbl, kw in [
        ("nopos_soft", {"gain_mode": "soft"}),
        ("nopos_thresh0.35", {"gain_mode": "thresh", "tau_ext": 0.35, "tau_sub": 0.35}),
        ("nopos_argmax", {"gain_mode": "argmax"}),
    ]:
        gen = sample_lsih_v2(host, plugin, q_te["feats"], q_te["masks"], 20, device, seed=0, **kw)
        dist = eval_cttp_and_jftsd(gen, te_caps, device)
        accr = eval_accr(gen, te_meta, device)
        res[lbl] = {**dist, **accr}
        print(
            f"[Synth-EX-NoPos][{lbl}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} "
            f"ACCR={accr['ACCR-All']:.4f} (Seg={accr['ACCR-Seg']:.4f}, Reg={accr['ACCR-Regime']:.4f}, Bg={accr['ACCR-Bg']:.4f}) "
            f"Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f} FTR={accr['False-Trigger-Rate']:.4f}",
            flush=True,
        )
    (ds_out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    res_p = run_precip(device, device_str)
    res_s = run_synthex(device)
    (OUT / "all_results.json").write_text(json.dumps({"precip_pure": res_p, "synthex": res_s}, indent=2), encoding="utf-8")
    print(f"\nSaved all results to {OUT / 'all_results.json'}", flush=True)


if __name__ == "__main__":
    main()
