"""Precompute and cache frozen Qwen3-Embedding-0.6B token hidden states for Synth-EX."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synth-ex"
CACHE_DIR = DATA / "qwen_cache"
MODEL_ID = os.environ.get("QWEN_MODEL", "Qwen/Qwen3-Embedding-0.6B")
MAX_LEN = 40


@torch.no_grad()
def encode_split(model, tok, caps: list[str], device: torch.device, batch_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(caps)
    feats = torch.zeros((n, MAX_LEN, model.config.hidden_size), dtype=torch.float16)
    masks = torch.zeros((n, MAX_LEN), dtype=torch.bool)
    for i in range(0, n, batch_size):
        batch = caps[i : i + batch_size]
        enc = tok(
            batch,
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(device)
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        feats[i : i + len(batch)] = out.last_hidden_state.to(dtype=torch.float16).cpu()
        masks[i : i + len(batch)] = enc["attention_mask"].bool().cpu()
    return feats, masks


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_ID} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(device).eval()

    for sp in ("train", "val", "test_id", "test_extreme", "test_morph_sub", "test_cf"):
        out_pt = CACHE_DIR / f"{sp}.pt"
        if out_pt.is_file():
            print(f"[{sp}] already cached, skipping.", flush=True)
            continue
        caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
        feats, masks = encode_split(model, tok, caps, device)
        torch.save({"feats": feats, "masks": masks}, out_pt)
        print(f"[{sp}] cached {feats.shape} to {out_pt}", flush=True)


if __name__ == "__main__":
    main()
