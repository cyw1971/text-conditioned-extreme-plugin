"""Evaluate global metrics (CTTP, J-FTSD, FID, ACCR-All, ACF-MAE) on PURE non-morphological Precipitation."""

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

from eval_tcep_bench import acf_vec  # noqa: E402
from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, frechet_distance, stats  # noqa: E402
from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, eval_physics, strip_appended_cues  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin, sample_lsih  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_verbalts_host import build_configs  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "trace-precip"
CACHE = DATA / "qwen_cache_pure"
KERNEL_NPZ = ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "nonmorph_precip_lsih"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])

    tr_caps = strip_appended_cues([str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)[:6000]])
    va_caps = strip_appended_cues([str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)[:600]])
    te_caps = strip_appended_cues([str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)])

    tr_x = np.load(DATA / "train_ts.npy")[:6000].astype(np.float32)
    va_x = np.load(DATA / "val_ts.npy")[:600].astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_meta_raw = {k: v[:6000] for k, v in np.load(DATA / "train_meta_gt.npz").items()}
    va_meta_raw = {k: v[:600] for k, v in np.load(DATA / "val_meta_gt.npz").items()}
    te_meta = dict(np.load(DATA / "test_meta_gt.npz"))
    tr_meta = add_ev_regime_to_meta(tr_meta_raw)

    # 1. Train frozen CTTP & AttrEvaluator on pure non-morphological weather narratives
    tr_ids, tr_mask, vocab = tokenize_text(tr_caps)
    va_ids, va_mask, _ = tokenize_text(va_caps, vocab=vocab)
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
    va_gt = extract_trace_targets(va_meta_raw)
    te_gt = extract_trace_targets(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    a_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True)
    for _ in range(20):
        attr.train()
        for xb, tb, rb in a_loader:
            out = attr(xb.to(device))
            l = F.cross_entropy(out["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(out["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    # Load cached Qwen3 pure narrative embeddings
    q_tr = torch.load(CACHE / "train6k.pt", map_location="cpu", weights_only=False)
    q_te = torch.load(CACHE / "test1k.pt", map_location="cpu", weights_only=False)
    qf_tr, qm_tr = q_tr["feats"], q_tr["masks"]
    qf_te, qm_te = q_te["feats"], q_te["masks"]

    # 2. Train VerbalTS-Qwen3 host
    diff_cfg, cond_cfg = build_configs(device_str)
    host = SynthEXVerbalTSQwen(diff_cfg, cond_cfg, qwen_dim=1024)
    opt_h = torch.optim.AdamW(host.parameters(), lr=2e-3, weight_decay=1e-4)
    sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=25)
    tp_single = torch.arange(128, dtype=torch.float32)
    h_loader = DataLoader(TensorDataset(torch.from_numpy(np.transpose(tr_x, (0, 2, 1))), qf_tr, qm_tr), batch_size=128, shuffle=True)
    for _ in range(25):
        host.train()
        for xb, fb, mb in h_loader:
            tp = tp_single.to(device).unsqueeze(0).expand(xb.shape[0], -1)
            l = host.forward_loss(xb.to(device), tp, fb.to(device), mb.to(device))
            opt_h.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(host.parameters(), 1.0); opt_h.step()
        sched_h.step()
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # Sample V0
    v0_gens = []
    with torch.no_grad():
        for i in range(0, len(qf_te), 128):
            fb, mb = qf_te[i : i + 128].to(device), qm_te[i : i + 128].to(device)
            tp = tp_single.to(device).unsqueeze(0).expand(fb.shape[0], -1)
            v0_gens.append(host.sample_ddim((fb.shape[0], 1, 128), tp, fb, mb)[:, 0, :].cpu().numpy())
    gen_v0 = np.concatenate(v0_gens, axis=0)
    np.save(OUT / "gen_v0.npy", gen_v0)

    # 3. Train LSIH-Seg3 plugin
    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), qf_tr, qm_tr, 20, 2, device)
    knpz = np.load(KERNEL_NPZ)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    opt_p = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=20)
    p_loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    tr_x_flat = tr_x[:, :, 0]
    for _ in range(20):
        plugin.train()
        for xh_b, t_b, idx_b in p_loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            loss = l_wav + 0.5 * l_ext_pk + 0.5 * l_bg + 0.5 * l_int
            opt_p.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt_p.step()
        sched_p.step()

    gen_lsih = sample_lsih(host, plugin, qf_te, qm_te, 20, device, seed=0)
    np.save(OUT / "gen_lsih.npy", gen_lsih)

    # 4. Evaluate global + extreme metrics
    @torch.no_grad()
    def _emb_ts(arr):
        return np.concatenate([cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(arr), 256)], axis=0)

    @torch.no_grad()
    def _emb_txt(ids, mask):
        return np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)

    ref_ts, ref_txt = _emb_ts(tr_x_flat), _emb_txt(tr_ids, tr_mask)
    mu_f, cov_f = stats(ref_ts)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    te_txt_emb = _emb_txt(te_ids, te_mask)

    res = {}
    for name, arr in [("GT (Oracle)", te_x), ("V0 (VerbalTS-Qwen3)", gen_v0), ("LSIH-Seg3 (Zero-Regex)", gen_lsih)]:
        g_ts = _emb_ts(arr)
        cttp_s = float(np.mean(np.sum(g_ts * te_txt_emb, axis=-1)) * 100.0)
        fid_s = frechet_distance(mu_f, cov_f, *stats(g_ts))
        jftsd_s = frechet_distance(mu_j, cov_j, *stats(np.concatenate([g_ts, te_txt_emb], axis=1)))
        with torch.no_grad():
            ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        accr_all = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == te_gt["seg_reg"]).mean()))
        acf_mae = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x))))
        phys = eval_physics(arr, te_meta["raw_ts"], te_meta, mu, sd)
        res[name] = {"CTTP": cttp_s, "J-FTSD": jftsd_s, "FID": fid_s, "ACCR-All": accr_all, "ACF-MAE": acf_mae, **phys}

    (OUT / "pure_nonmorph_global_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
