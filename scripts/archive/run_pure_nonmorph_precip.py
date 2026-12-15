"""Test zero-regex LSIH-Seg3 directly on PURE non-morphological precipitation text.

Completely strips the appended synthetic cue ('It has ...' / 'Overall, no local spikes appear.'),
leaving 100% original weather narrative descriptions. Uses frozen Qwen3-Embedding-0.6B.
"""

from __future__ import annotations

import json
import os
import re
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

from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME, stft_1d  # noqa: E402
from plugin.text_parser import parse_caption_intent  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin, sample_lsih  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_verbalts_host import MaskedTextProjector, build_configs  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "trace-precip"
CACHE = DATA / "qwen_cache_pure"
KERNEL_NPZ = ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "nonmorph_precip_lsih"
RAW_THR = 2.0
RAW_SEV = 8.0


def strip_appended_cues(caps: list[str]) -> list[str]:
    out = []
    for c in caps:
        s = str(c)
        s = re.sub(r"\s*It has (?:an extreme|a moderate) rainfall spike.*$", "", s)
        s = re.sub(r"\s*Overall, no local spikes appear\.\s*$", "", s)
        out.append(s.strip())
    return out


@torch.no_grad()
def encode_qwen(caps: list[str], out_pt: Path, device: torch.device, max_len: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    if out_pt.is_file():
        d = torch.load(out_pt, map_location="cpu", weights_only=False)
        return d["feats"], d["masks"]
    from transformers import AutoModel, AutoTokenizer
    model_id = os.environ.get("QWEN_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    print(f"Encoding {len(caps)} pure narratives -> {out_pt.name}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModel.from_pretrained(model_id, dtype=torch.float16).to(device).eval()
    feats = torch.zeros((len(caps), max_len, mdl.config.hidden_size), dtype=torch.float16)
    masks = torch.zeros((len(caps), max_len), dtype=torch.bool)
    for i in range(0, len(caps), 128):
        batch = caps[i : i + 128]
        enc = tok(batch, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out = mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        feats[i : i + len(batch)] = out.last_hidden_state.to(dtype=torch.float16).cpu()
        masks[i : i + len(batch)] = enc["attention_mask"].bool().cpu()
    torch.save({"feats": feats, "masks": masks}, out_pt)
    del mdl
    torch.cuda.empty_cache()
    return feats, masks


def add_ev_regime_to_meta(meta: dict) -> dict:
    """Attach ev_regime (1=sub, 2=ext) from raw_ts peaks for LSIH target builder."""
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


def eval_physics(gen_norm: np.ndarray, gt_raw: np.ndarray, meta_gt: dict, mu: float, sd: float) -> dict:
    gen_raw = gen_norm * sd + mu
    gt_max, gen_max = gt_raw.max(axis=1), gen_raw.max(axis=1)
    is_e_gt, is_e_gen = gt_max > RAW_THR, gen_max > RAW_THR
    tp = np.sum(is_e_gt & is_e_gen)
    fp = np.sum((~is_e_gt) & is_e_gen)
    fn = np.sum(is_e_gt & (~is_e_gen))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    far = float(np.mean(is_e_gen[~is_e_gt])) if np.any(~is_e_gt) else 0.0

    has_ann = meta_gt["ev_valid"].sum(axis=1) > 0
    gt_arg, gen_arg = np.argmax(gt_raw, axis=1), np.argmax(gen_raw, axis=1)
    to_seg = lambda a: np.where(a < 42, 0, np.where(a < 85, 1, 2))
    seg_acc = float(np.mean(to_seg(gen_arg[has_ann]) == to_seg(gt_arg[has_ann])))
    loc_mae = float(np.mean(np.abs(gen_arg[has_ann] - gt_arg[has_ann])))
    amp_mae = float(np.mean(np.abs(gen_max[has_ann] - gt_max[has_ann])))

    from scipy.stats import wasserstein_distance
    gt_exc = gt_raw[gt_raw > RAW_THR] - RAW_THR
    gen_exc = gen_raw[gen_raw > RAW_THR] - RAW_THR
    pot_w1 = float(wasserstein_distance(gt_exc, gen_exc)) if len(gen_exc) > 0 else float("nan")
    return {
        "Ext-F1@2.0": float(f1),
        "Norm-FAR@2.0": far,
        "Seg-Acc": seg_acc,
        "Peak-Loc-MAE": loc_mae,
        "Peak-Amp-MAE": amp_mae,
        "POT-Tail-W1": pot_w1,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"

    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])

    # Use 6000 train / 600 val / 1000 test pure narratives for fast rigorous test
    tr_caps_pure = strip_appended_cues([str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)[:6000]])
    va_caps_pure = strip_appended_cues([str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)[:600]])
    te_caps_pure = strip_appended_cues([str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)])

    # Report how often old hard regex triggers on pure non-morphological narratives!
    regex_hits = np.mean([parse_caption_intent(c)["has_extreme"] for c in te_caps_pure])
    print(f"Sample pure narrative: {te_caps_pure[0][:140]}", flush=True)
    print(f"Hard-regex trigger rate on pure non-morphological test text: {regex_hits*100:.2f}%", flush=True)

    qf_tr, qm_tr = encode_qwen(tr_caps_pure, CACHE / "train6k.pt", device)
    qf_va, qm_va = encode_qwen(va_caps_pure, CACHE / "val600.pt", device)
    qf_te, qm_te = encode_qwen(te_caps_pure, CACHE / "test1k.pt", device)

    tr_x = np.load(DATA / "train_ts.npy")[:6000].astype(np.float32)
    va_x = np.load(DATA / "val_ts.npy")[:600].astype(np.float32)
    te_meta = dict(np.load(DATA / "test_meta_gt.npz"))
    tr_meta = add_ev_regime_to_meta({k: v[:6000] for k, v in np.load(DATA / "train_meta_gt.npz").items()})

    # Train VerbalTS-Qwen3 host on pure non-morphological narratives
    diff_cfg, cond_cfg = build_configs(device_str)
    host = SynthEXVerbalTSQwen(diff_cfg, cond_cfg, qwen_dim=1024)
    opt_h = torch.optim.AdamW(host.parameters(), lr=2e-3, weight_decay=1e-4)
    sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=25)
    tp_single = torch.arange(128, dtype=torch.float32)
    tr_l = DataLoader(TensorDataset(torch.from_numpy(np.transpose(tr_x, (0, 2, 1))), qf_tr, qm_tr), batch_size=128, shuffle=True)

    for ep in range(1, 26):
        host.train()
        ls = []
        for xb, fb, mb in tr_l:
            xb, fb, mb = xb.to(device), fb.to(device), mb.to(device)
            tp = tp_single.to(device).unsqueeze(0).expand(xb.shape[0], -1)
            loss = host.forward_loss(xb, tp, fb, mb)
            opt_h.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(host.parameters(), 1.0)
            opt_h.step()
            ls.append(float(loss.detach()))
        sched_h.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Host-PureText] ep {ep:02d}/25 loss={np.mean(ls):.4f}", flush=True)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # Sample V0 baseline on pure narratives
    v0_gens = []
    with torch.no_grad():
        for i in range(0, len(qf_te), 128):
            fb, mb = qf_te[i : i + 128].to(device), qm_te[i : i + 128].to(device)
            tp = tp_single.to(device).unsqueeze(0).expand(fb.shape[0], -1)
            v0_gens.append(host.sample_ddim((fb.shape[0], 1, 128), tp, fb, mb)[:, 0, :].cpu().numpy())
    gen_v0 = np.concatenate(v0_gens, axis=0)
    res_v0 = eval_physics(gen_v0, te_meta["raw_ts"], te_meta, mu, sd)
    print(f"[V0 PureText] {json.dumps(res_v0)}", flush=True)

    # Cache host latents for LSIH-Seg3 plugin
    from train_plugin_qwen_host import cache_qwen_host_latents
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

    for ep in range(1, 21):
        plugin.train()
        tot_l, int_l = [], []
        for xh_b, t_b, idx_b in p_loader:
            xh_b, t_b = xh_b.to(device), t_b.to(device)
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            fb, mb = qf_tr[idx_np].to(device), qm_tr[idx_np].to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)

            out = plugin(xh_b, t_b, fb, mb)
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)

            loss = l_wav + 0.5 * l_ext_pk + 0.5 * l_bg + 0.5 * l_int
            opt_p.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt_p.step()
            tot_l.append(float(loss.detach()))
            int_l.append(float(l_int.detach()))
        sched_p.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[LSIH-Seg3 PureText] ep {ep:02d}/20 loss={np.mean(tot_l):.4f} l_intent={np.mean(int_l):.4f}", flush=True)

    gen_lsih = sample_lsih(host, plugin, qf_te, qm_te, 20, device, seed=0)
    res_lsih = eval_physics(gen_lsih, te_meta["raw_ts"], te_meta, mu, sd)
    print(f"[LSIH-Seg3 PureText] {json.dumps(res_lsih)}", flush=True)

    summary = {
        "hard_regex_trigger_rate": float(regex_hits),
        "V0_PureText": res_v0,
        "LSIH_Seg3_PureText": res_lsih,
    }
    (OUT / "pure_nonmorph_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
