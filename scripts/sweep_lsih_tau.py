"""Fast inference-only sweep of (tau_ext, tau_sub) on saved unified single-stage LSIH-Seg3 checkpoints:
  - Transportation (outputs/transport_lsih_unified/lsih_unified.pt)
  - Synth-EX       (outputs/lsih_gain_sharpening/synthex/lsih_seg3.pt)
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
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets  # noqa: E402
from run_transport_lsih_unified import eval_transport_physics, sample_hybrid_lsih  # noqa: E402
from synthex.eval_models import tokenize_text  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin, sample_lsih  # noqa: E402
from train_plugin import compute_bin_std  # noqa: E402
from train_verbalts_host import SynthEXVerbalTS  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

TAUS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55]


def sweep_transport(device: torch.device) -> list[dict]:
    print("\n=== SWEEP: Transportation (LSIH-Seg3 + smooth_out) ===", flush=True)
    DATA = ROOT / "data" / "e4gen-transport"
    meta_info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd = float(meta_info["mu"]), float(meta_info["sd"])
    tr_x = np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy")[:, :, 0].astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    te_meta = dict(np.load(DATA / "test_meta_gt.npz"))
    q_te = torch.load(DATA / "qwen_cache" / "test.pt", map_location="cpu", weights_only=False)

    ckpt = torch.load(ROOT / "outputs" / "transport_verbalts_host" / "best.pt", map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    host = SynthEXVerbalTS(ckpt["diff_cfg"], ckpt["cond_cfg"], vocab_size=len(vocab))
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    knpz = np.load(ROOT / "outputs" / "transport_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(ROOT / "outputs" / "transport_lsih_unified" / "lsih_unified.pt", map_location=device, weights_only=False))

    # Train AttrEvaluator (same seed as run_transport_lsih_unified.py)
    torch.manual_seed(0)
    tr_gt = extract_transport_targets(tr_meta)
    te_gt = extract_transport_targets(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    a_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=128, shuffle=True)
    for _ in range(40):
        attr.train()
        for xb, tb, rb in a_loader:
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    rows = []
    for tau in TAUS:
        gen = sample_hybrid_lsih(host, plugin, te_caps, vocab, q_te["feats"], q_te["masks"], 20, device, gain_mode="thresh", tau_ext=tau, tau_sub=tau, lock_mode="smooth_out", seed=0)
        with torch.no_grad():
            ao = attr(torch.from_numpy(gen.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        gt_reg = te_gt["seg_reg"]
        accr = float(0.5 * ((pt == te_gt["seg_topo"]).mean() + (pr == gt_reg).mean()))
        ext_hit = float((pr[gt_reg == 2] == 2).mean())
        sub_comp = float((pr[gt_reg == 1] == 1).mean())
        ftr = float((pr[gt_reg == 0] > 0).mean())
        phys = eval_transport_physics(gen, te_x, te_meta["raw_ts"], te_meta, mu, sd)
        r = {"tau": tau, "ACCR-All": accr, "Ext-Hit": ext_hit, "Sub-Comp": sub_comp, "FTR": ftr, "Seg-Acc": phys["Seg-Acc"], "Amp-MAE": phys["Peak-Amp-MAE"], "POT-W1": phys["POT-Tail-W1"], "ACF-MAE": phys["ACF-MAE"]}
        rows.append(r)
        print(f"  tau={tau:.2f} | ACCR={accr:.4f} Ext-Hit={ext_hit:.4f} Sub-Comp={sub_comp:.4f} FTR={ftr:.4f} Seg-Acc={phys['Seg-Acc']:.4f} Amp-MAE={phys['Peak-Amp-MAE']:.4f} POT-W1={phys['POT-Tail-W1']:.4f}", flush=True)
    return rows


def sweep_synthex(device: torch.device) -> list[dict]:
    print("\n=== SWEEP: Synth-EX (LSIH-Seg3 + smooth_out) ===", flush=True)
    DATA = ROOT / "data" / "synth-ex"
    ckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    te_caps = [str(c) for c in np.load(DATA / "test_id_text_caps.npy", allow_pickle=True)]
    te_meta = dict(np.load(DATA / "test_id_meta_gt.npz"))
    q_te = torch.load(DATA / "qwen_cache" / "test_id.pt", map_location="cpu", weights_only=False)
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plugin.load_state_dict(torch.load(ROOT / "outputs" / "lsih_gain_sharpening" / "synthex" / "lsih_seg3.pt", map_location=device, weights_only=False))
    plugin.gain_mode = "thresh"

    rows = []
    for tau in TAUS:
        plugin.tau_ext = tau
        plugin.tau_sub = tau
        gen = sample_lsih(host, plugin, q_te["feats"], q_te["masks"], 20, device, seed=0)
        accr = eval_accr(gen, te_meta, device)
        r = {"tau": tau, "ACCR-All": accr["ACCR-All"], "Ext-Hit": accr["Extreme-Hit"], "Sub-Comp": accr["Sub-Compliance"], "FTR": accr["False-Trigger-Rate"]}
        rows.append(r)
        print(f"  tau={tau:.2f} | ACCR={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f} FTR={accr['False-Trigger-Rate']:.4f}", flush=True)
    return rows


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {"transportation": sweep_transport(device), "synthex": sweep_synthex(device)}
    out = ROOT / "outputs" / "lsih_gain_sharpening" / "tau_sweep.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}", flush=True)


if __name__ == "__main__":
    main()
