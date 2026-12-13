"""Train & sample frozen VerbalTS host baseline on Synth-EX (local RTX 5060 or XEC 4090).

Uses the official VerbalTS multi-patch diffusion backbone + TextProjectorMVarMScaleMStep
with a clean token encoder over Synth-EX's diverse natural-language captions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))

from models.conditional_generator import ConditionalGenerator  # noqa: E402
from models.encoders.cond_projector import TextProjectorMVarMScaleMStep  # noqa: E402
from synthex.eval_models import tokenize_text  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
OUT = ROOT / "outputs" / "verbalts_host"


class CausalTextEncoder(nn.Module):
    """Lightweight causal Transformer encoder over tokenized Synth-EX captions."""

    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, max_len: int = 64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.net = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor):
        h = self.tok_emb(ids) + self.pos_emb[:, : ids.shape[1], :]
        pad = ~mask
        L = ids.shape[1]
        causal = torch.triu(torch.ones(L, L, device=ids.device, dtype=torch.bool), diagonal=1)
        out = self.net(h, mask=causal, src_key_padding_mask=pad)
        return out, pad


class MaskedTextProjector(TextProjectorMVarMScaleMStep):
    def forward(self, attr, diffusion_step, pad=None):
        batch = attr.shape[0]
        var_emb = self.var_emb.expand(batch, -1, -1)
        mvar_attr = self.var_cross_attn(tgt=var_emb, memory=attr, memory_key_padding_mask=pad)
        mvar_attr = mvar_attr[:, :, None, :]

        scale_emb = self.scale_emb.expand(batch, -1, -1)
        mscale_attr = self.scale_cross_attn(tgt=scale_emb, memory=attr, memory_key_padding_mask=pad)
        mscale_attr = mscale_attr[:, None, :, :].expand(-1, self.n_var, -1, -1)

        step_emb = self.step_emb.expand(batch, -1, -1)
        mstep_attr = self.step_cross_attn(tgt=step_emb, memory=attr, memory_key_padding_mask=pad)
        indices = (diffusion_step // self.seg_size)[:, None, None]
        mstep_attr = torch.gather(mstep_attr, dim=1, index=indices.expand(-1, -1, mstep_attr.shape[-1]))
        mstep_attr = mstep_attr[:, None, :, :].expand(-1, self.n_var, -1, -1)

        return self.proj_out(mvar_attr + mscale_attr + mstep_attr)


class SynthEXVerbalTS(ConditionalGenerator):
    def __init__(self, diff_configs: dict, cond_configs: dict, vocab_size: int):
        nn.Module.__init__(self)
        self.device = diff_configs["device"]
        self.diff_configs = diff_configs
        self.cond_configs = cond_configs
        text = cond_configs["text"]
        diff = diff_configs["diffusion"]
        self.attr_en = CausalTextEncoder(vocab_size, d_model=text["text_emb"], n_heads=4).to(self.device)
        self.cond_projector = MaskedTextProjector(
            n_var=diff["n_var"],
            n_scale=diff["multipatch_num"],
            n_steps=diff["num_steps"],
            n_stages=text["num_stages"],
            dim_in=text["text_emb"],
            dim_out=diff["channels"],
        ).to(self.device)
        self._init_diff(diff_configs)

    def forward_loss(self, ts: torch.Tensor, tp: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tokens, pad = self.attr_en(ids, mask)
        B = ts.shape[0]
        t = torch.randint(0, self.generator.num_steps, (B,), device=self.device)
        attr_emb = self.cond_projector(tokens, t, pad)
        return self.generator._noise_estimation_loss(ts, tp, attr_emb, t)["all"]

    @torch.no_grad()
    def sample_ddim(self, ts_shape: tuple[int, ...], tp: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tokens, pad = self.attr_en(ids, mask)
        B = ts_shape[0]
        x = torch.randn(ts_shape, device=self.device)
        for step in range(self.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=self.device, dtype=torch.long)
            attr_emb = self.cond_projector(tokens, t, pad)
            pred_noise, _ = self.generator.predict_noise(x, tp, attr_emb, t)
            x = self.generator.ddim.reverse(x, pred_noise, t, noise, is_determin=True)
        return x


def build_configs(device_str: str) -> tuple[dict, dict]:
    diff = {
        "device": device_str,
        "generator_pretrain_path": "",
        "diffusion": {
            "type": "Text2Ts",
            "condition_type": "adaLN",
            "layers": 3,
            "channels": 64,
            "nheads": 8,
            "diffusion_embedding_dim": 128,
            "is_linear": False,
            "L_patch_len": 3,
            "multipatch_num": 3,
            "base_patch": 4,
            "attention_mask_type": "parallel",
            "beta_start": 0.0001,
            "beta_end": 0.5,
            "schedule": "quad",
            "num_steps": 50,
            "n_var": 1,
            "var_dep_type": "DEP",
            "text_projector": "var_scale_diffstep_multi",
            "side": {"num_var": 1, "var_emb": 16, "time_emb": 112},
        },
    }
    cond = {
        "device": device_str,
        "cond_modal": "text",
        "generator_pretrain_path": "",
        "text": {
            "text_projector": "var_scale_diffstep_multi",
            "num_stages": 3,
            "text_emb": 64,
            "output_type": "all",
        },
    }
    return diff, cond


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data_dir", type=Path, default=DATA)
    parser.add_argument("--out_dir", type=Path, default=OUT)
    parser.add_argument("--test_splits", nargs="+", default=["test_id", "test_extreme", "test_morph_sub", "test_cf"])
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    out_dir: Path = args.out_dir

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    # Load train/val
    tr_x = np.load(data_dir / "train_ts.npy").astype(np.float32)  # (N, 128, 1)
    tr_x = np.transpose(tr_x, (0, 2, 1))  # (N, 1, 128) for VerbalTS
    va_x = np.load(data_dir / "val_ts.npy").astype(np.float32)
    va_x = np.transpose(va_x, (0, 2, 1))
    tr_caps = [str(c) for c in np.load(data_dir / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(data_dir / "val_text_caps.npy", allow_pickle=True)]

    tr_ids, tr_mask, vocab = tokenize_text(tr_caps)
    va_ids, va_mask, _ = tokenize_text(va_caps, vocab=vocab)
    tp_single = torch.arange(128, dtype=torch.float32)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_ids), torch.from_numpy(tr_mask)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(va_x), torch.from_numpy(va_ids), torch.from_numpy(va_mask)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    diff_cfg, cond_cfg = build_configs(device_str)
    model = SynthEXVerbalTS(diff_cfg, cond_cfg, vocab_size=len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_losses = []
        for xb, ib, mb in tr_loader:
            xb, ib, mb = xb.to(device), ib.to(device), mb.to(device)
            tp = tp_single.to(device).unsqueeze(0).expand(xb.shape[0], -1)
            loss = model.forward_loss(xb, tp, ib, mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.detach()))
        sched.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for xb, ib, mb in va_loader:
                xb, ib, mb = xb.to(device), ib.to(device), mb.to(device)
                tp = tp_single.to(device).unsqueeze(0).expand(xb.shape[0], -1)
                va_losses.append(float(model.forward_loss(xb, tp, ib, mb)))
        va_loss = float(np.mean(va_losses))
        if va_loss < best_val:
            best_val = va_loss
            torch.save({"model": model.state_dict(), "vocab": vocab, "diff_cfg": diff_cfg, "cond_cfg": cond_cfg}, out_dir / "best.pt")
        if ep % 5 == 0 or ep == 1:
            print(f"[VerbalTS-Host] epoch {ep:02d}/{args.epochs} train={np.mean(tr_losses):.4f} val={va_loss:.4f}", flush=True)

    # Sample test splits using best checkpoint
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for split in args.test_splits:
        caps = [str(c) for c in np.load(data_dir / f"{split}_text_caps.npy", allow_pickle=True)]
        ids, mask, _ = tokenize_text(caps, vocab=vocab)
        gens = []
        for i in range(0, len(caps), 128):
            ib = torch.from_numpy(ids[i : i + 128]).to(device)
            mb = torch.from_numpy(mask[i : i + 128]).to(device)
            tp = tp_single.to(device).unsqueeze(0).expand(ib.shape[0], -1)
            out = model.sample_ddim((ib.shape[0], 1, 128), tp, ib, mb)
            gens.append(out[:, 0, :].cpu().numpy())
        gen_arr = np.concatenate(gens, axis=0).astype(np.float32)
        np.save(out_dir / f"gen_{split}.npy", gen_arr)
        print(f"Sampled {split}: {gen_arr.shape}", flush=True)


if __name__ == "__main__":
    main()
