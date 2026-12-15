"""SIST-style validation-set t_lock sweep for T2S + V3.1 (hard) on Synth-EX.

Sweeps t_lock in {0, 1, 2, 3, 4, 5, 6} on val (512 samples, seed=42, paired noise),
selects champion by Joint (ACCR-All + CTTP) criterion, and verifies on all 4 test splits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
sys.path.insert(0, str(T2S_DIR))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_t2s_synthex import T2SWithQwenProj, load_pooled_qwen  # noqa: E402
from model.pretrained.vqvae import vqvae as T2SVQVAE  # noqa: E402
from train_plugin_t2s_host import sample_t2s_with_plugin  # noqa: E402
from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from plugin import ExtremeAffinePlugin  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
HOST_DIR = ROOT / "outputs" / "t2s_qwen_host"
KERNEL_NPZ = ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz"
PLUGIN_DIR = ROOT / "outputs" / "t2s_qwen_plus_v31_kshape"
OUT_DIR = PLUGIN_DIR / "val_tlock_search"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(HOST_DIR / "lavae.pt", map_location=device, weights_only=False))
    ae.eval()

    dckpt = torch.load(HOST_DIR / "best_dit.pt", map_location=device, weights_only=False)
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(dckpt["model"])
    host.eval()
    steps = int(dckpt.get("steps", 50))
    cfg_scale = float(dckpt.get("cfg_scale", 3.0))

    knpz = np.load(KERNEL_NPZ)
    pckpt = torch.load(PLUGIN_DIR / "plugin.pt", map_location=device, weights_only=False)
    plugin = ExtremeAffinePlugin(
        vocab_size=10,
        kernels_real=knpz["kernels_real"],
        kernels_imag=knpz["kernels_imag"],
        bin_std=pckpt["bin_std"],
        d_model=64,
        n_steps=steps,
        txt_in_dim=1024,
        kernel_pol=knpz["polarity"] if "polarity" in knpz else None,
    ).to(device)
    plugin.load_state_dict(pckpt["plugin"])
    plugin.eval()
    t_ca = int(pckpt["t_ca"])

    # Fixed 512-sample val subset (SIST protocol)
    val_caps_all = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]
    val_meta_all = dict(np.load(DATA / "val_meta_gt.npz"))
    q_val = torch.load(QWEN_CACHE / "val.pt", map_location="cpu", weights_only=False)
    val_pooled_all = load_pooled_qwen("val")

    idx = np.random.default_rng(2026).permutation(len(val_caps_all))[:512]
    val_caps = [val_caps_all[i] for i in idx]
    val_meta = {k: v[idx] for k, v in val_meta_all.items()}
    qf_val, qm_val = q_val["feats"][idx], q_val["masks"][idx]
    val_pooled = val_pooled_all[idx]

    val_grid = []
    for tl in (0, 1, 2, 3, 4, 5, 6):
        gen = sample_t2s_with_plugin(
            host, ae, plugin, val_caps, val_pooled, qf_val, qm_val, t_ca, device,
            steps=steps, cfg_scale=cfg_scale, lock_mode="hard", t_lock=tl, seed=42,
        )
        dist = eval_cttp_and_jftsd(gen, val_caps, device)
        accr = eval_accr(gen, val_meta, device)
        joint = 0.5 * accr["ACCR-All"] + 0.5 * (dist["CTTP"] / 100.0)
        row = {"t_lock": tl, "joint_score": joint, **dist, **accr}
        val_grid.append(row)
        print(
            f"[val] t_lock={tl} | CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} "
            f"ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} "
            f"Sub-Comp={accr['Sub-Compliance']:.4f} joint={joint:.4f}",
            flush=True,
        )

    champ = max(val_grid, key=lambda r: r["joint_score"])
    print(f"\n[CHAMPION] t_lock={champ['t_lock']} (joint={champ['joint_score']:.4f})", flush=True)

    # Verify champion on all 4 test splits
    test_verify = {}
    for sp in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
        caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
        meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        sp_pooled = load_pooled_qwen(sp)
        gen = sample_t2s_with_plugin(
            host, ae, plugin, caps, sp_pooled, q_sp["feats"], q_sp["masks"], t_ca, device,
            steps=steps, cfg_scale=cfg_scale, lock_mode="hard", t_lock=champ["t_lock"], seed=0,
        )
        np.save(OUT_DIR / f"gen_{sp}_tlock{champ['t_lock']}.npy", gen)
        dist = eval_cttp_and_jftsd(gen, caps, device)
        accr = eval_accr(gen, meta, device)
        test_verify[sp] = {**dist, **accr}
        print(
            f"[TEST][{sp}] t_lock={champ['t_lock']} | CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} "
            f"ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f}",
            flush=True,
        )

    (OUT_DIR / "val_tlock_results.json").write_text(
        json.dumps({"val_grid": val_grid, "champion": champ, "test_verify": test_verify}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
