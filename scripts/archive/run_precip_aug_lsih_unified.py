"""Run unified single-stage LSIH-Seg3 + thresh_0.35 + spec_tlock4 on augmented Precipitation
(16,000 train / 1,000 test, event-grounded segment & regime cues), 3-seed strict same-seed eval.
Reuses frozen host outputs/trace_verbalts_host/best.pt and outputs/trace_kernels/unit_kernels_15x9.npz.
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

from eval_handover_methods import sample_with_handover  # noqa: E402
from eval_joint_lsih import avg_dicts, train_single_stage  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from eval_trace_tcep import extract_trace_targets  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, frechet_distance, stats  # noqa: E402
from run_pure_nonmorph_precip import add_ev_regime_to_meta, encode_qwen, eval_physics  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin  # noqa: E402
from train_plugin import cache_host_latents, compute_bin_std  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS  # noqa: E402

DATA = ROOT / "data" / "trace-precip"
CACHE = DATA / "qwen_cache_aug"
HOST_CKPT = ROOT / "outputs" / "trace_verbalts_host" / "best.pt"
KERNEL_NPZ = ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "precip_aug_lsih_unified"
SEEDS = [0, 1, 2]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)  # (16000, 128, 1)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)  # (1000, 128)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta_raw = dict(np.load(DATA / "train_meta_gt.npz"))
    te_meta_raw = dict(np.load(DATA / "test_meta_gt.npz"))
    tr_meta = add_ev_regime_to_meta(tr_meta_raw)

    print(f"Sample augmented cap: {tr_caps[0][:160]}", flush=True)
    qf_tr, qm_tr = encode_qwen(tr_caps, CACHE / "train16k.pt", device, max_len=64)
    qf_te, qm_te = encode_qwen(te_caps, CACHE / "test1k.pt", device, max_len=64)

    ckpt = torch.load(HOST_CKPT, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()
    tr_ids, tr_mask, _ = tokenize_text(tr_caps, vocab=vocab)
    te_ids, te_mask, _ = tokenize_text(te_caps, vocab=vocab)

    knpz = np.load(KERNEL_NPZ)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    torch.manual_seed(0)
    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug_ckpt = OUT / "lsih_seg3_aug.pt"
    if plug_ckpt.is_file():
        print("Loading saved lsih_seg3_aug.pt...", flush=True)
        plugin.load_state_dict(torch.load(plug_ckpt, map_location=device, weights_only=False))
    else:
        print("Caching frozen host latents (16k, 1x, t in [0, 20])...", flush=True)
        x0_hats, t_cache, idx_cache = cache_host_latents(host, np.transpose(tr_x, (0, 2, 1)), tr_ids, tr_mask, 20, 1, device)
        train_single_stage(plugin, x0_hats, t_cache, idx_cache, tr_x[:, :, 0], tr_meta, qf_tr, qm_tr, device, epochs=20, label="PrecipAug-LSIH")
        torch.save(plugin.state_dict(), plug_ckpt)

    # Train evaluators (CTTP + AttrEvaluator)
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(15):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=256, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt, te_gt = extract_trace_targets(tr_meta_raw), extract_trace_targets(te_meta_raw)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(18):
        attr.train()
        for xb, tb, rb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True):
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

    ref_ts, ref_txt = _ets(tr_x[:, :, 0]), _etxt(c_ids, c_m)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    te_txt = _etxt(te_c_ids, te_c_m)

    def _eval_arr(arr):
        gts = _ets(arr)
        cttp_s = float(np.mean(np.sum(gts * te_txt, axis=-1)) * 100.0)
        jftsd_s = frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, te_txt], axis=1)))
        with torch.no_grad():
            ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        gt_reg = te_gt["seg_reg"]
        accr = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == gt_reg).mean()))
        ext_h = float((pr[gt_reg == 2] == 2).mean())
        sub_c = float((pr[gt_reg == 1] == 1).mean())
        ftr = float((pr[gt_reg == 0] > 0).mean())
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x))))
        phys = eval_physics(arr, te_meta_raw["raw_ts"], te_meta_raw, mu, sd)
        return {"CTTP": cttp_s, "J-FTSD": jftsd_s, "ACCR-All": accr, "Ext-Hit": ext_h, "Sub-Comp": sub_c, "FTR": ftr, "ACF-MAE": acf_m, **phys}

    res = {}
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    for name, ho in [("V0", None), ("LSIH_smooth", "smooth_out"), ("LSIH_spec_tlock4", "spec_tlock4"), ("LSIH_tlock4", "t_lock4")]:
        ds = []
        for s in SEEDS:
            if ho is None:
                torch.manual_seed(s)
                vs = []
                with torch.no_grad():
                    for i in range(0, len(te_caps), 128):
                        ib = torch.from_numpy(te_ids[i : i + 128]).to(device)
                        mb = torch.from_numpy(te_mask[i : i + 128]).to(device)
                        vs.append(host.sample_ddim((ib.shape[0], 1, 128), tp_single.unsqueeze(0).expand(ib.shape[0], -1), ib, mb)[:, 0, :].cpu().numpy())
                arr = np.concatenate(vs, axis=0)
            else:
                arr = sample_with_handover(host, plugin, qf_te, qm_te, 20, device, handover=ho, host_is_qwen=False, caps=te_caps, vocab=vocab, seed=s)
            ds.append(_eval_arr(arr))
        avg = avg_dicts(ds)
        res[name] = avg
        print(f"  [{name:18s}] CTTP={avg['CTTP']:.2f} J-FTSD={avg['J-FTSD']:.3f} ACCR={avg['ACCR-All']:.4f} Ext-Hit={avg['Ext-Hit']:.4f} Sub-Comp={avg['Sub-Comp']:.4f} FTR={avg['FTR']:.4f} Seg={avg['Seg-Acc']:.4f} Amp={avg['Peak-Amp-MAE']:.2f} POT={avg['POT-Tail-W1']:.3f} ACF={avg['ACF-MAE']:.4f}", flush=True)

    (OUT / "precip_aug_3seed_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT / 'precip_aug_3seed_results.json'}", flush=True)


if __name__ == "__main__":
    main()
