"""Sweep t_lock values on saved V3.2 plugin checkpoint without retraining."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_synthex import eval_accr, eval_cttp_and_jftsd
from plugin import ExtremeAffinePlugin
from train_plugin import sample_with_plugin
from train_verbalts_host import SynthEXVerbalTS


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hckpt = torch.load(ROOT / "outputs/verbalts_host/best.pt", map_location=dev, weights_only=False)
    vocab = hckpt["vocab"]
    host = SynthEXVerbalTS(hckpt["diff_cfg"], hckpt["cond_cfg"], len(vocab))
    host.load_state_dict(hckpt["model"])
    host.eval()

    pckpt = torch.load(ROOT / "outputs/host120_plugin_v3_2/plugin.pt", map_location=dev, weights_only=False)
    knpz = np.load(ROOT / "outputs/spectral_kernels/unit_kernels_15x9.npz")
    plugin = ExtremeAffinePlugin(len(vocab), knpz["kernels_real"], knpz["kernels_imag"], pckpt["bin_std"]).to(dev)
    plugin.load_state_dict(pckpt["plugin"])
    plugin.eval()

    for tl in (0, 2):
        out_dir = ROOT / f"outputs/host120_v3_2_tlock{tl}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for sp in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
            caps = [str(c) for c in np.load(ROOT / f"data/synth-ex/{sp}_text_caps.npy", allow_pickle=True)]
            meta = dict(np.load(ROOT / f"data/synth-ex/{sp}_meta_gt.npz"))
            gen = sample_with_plugin(host, plugin, caps, vocab, 16, dev, seed=0, t_lock=tl)
            np.save(out_dir / f"gen_{sp}.npy", gen)
            d = eval_cttp_and_jftsd(gen, caps, dev)
            a = eval_accr(gen, meta, dev)
            print(
                f"t_lock={tl} | {sp:14s} | CTTP={d['CTTP']:.2f} JFTSD={d['J-FTSD']:.3f} "
                f"ACCR={a['ACCR-All']:.3f} Seg={a['ACCR-Seg']:.3f} "
                f"Ext={a['Extreme-Hit']:.3f} Sub={a['Sub-Compliance']:.3f} "
                f"Dbl={a['Double-Peak-Recall']:.3f} FTR={a['False-Trigger-Rate']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
