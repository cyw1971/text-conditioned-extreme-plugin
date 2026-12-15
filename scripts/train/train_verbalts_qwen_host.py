"""Train & sample frozen VerbalTS host with pretrained Qwen3-Embedding-0.6B frontend on Synth-EX.

Replaces the lightweight 2-layer CausalTextEncoder with frozen Qwen3-Embedding-0.6B
token hidden states (1024-dim) + trainable 2-layer MLP adapter (1024 -> 512 -> 64),
matching the official VerbalTS architecture (pretrain_model_dim -> textemb_hidden_dim=512
-> text_emb=64 -> MaskedTextProjector -> ConditionalGenerator).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from models.conditional_generator import ConditionalGenerator  # noqa: E402
from train_verbalts_host import MaskedTextProjector, build_configs  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT = ROOT / "outputs" / "verbalts_qwen_host"


class QwenTextAdapter(nn.Module):
    """Official VerbalTS-style MLP projection from pretrained LLM token dim -> text_emb (64)."""

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 512, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, feats: torch.Tensor, mask: torch.Tensor):
        out = self.net(feats.float())
        pad = ~mask
        return out, pad


class SynthEXVerbalTSQwen(ConditionalGenerator):
    def __init__(self, diff_configs: dict, cond_configs: dict, qwen_dim: int = 1024):
        nn.Module.__init__(self)
        self.device = diff_configs["device"]
        self.diff_configs = diff_configs
        self.cond_configs = cond_configs
        text = cond_configs["text"]
        diff = diff_configs["diffusion"]
        self.attr_en = QwenTextAdapter(in_dim=qwen_dim, hidden_dim=512, out_dim=text["text_emb"]).to(self.device)
        self.cond_projector = MaskedTextProjector(
            n_var=diff["n_var"],
            n_scale=diff["multipatch_num"],
            n_steps=diff["num_steps"],
            n_stages=text["num_stages"],
            dim_in=text["text_emb"],
            dim_out=diff["channels"],
        ).to(self.device)
        self._init_diff(diff_configs)

    def forward_loss(self, ts: torch.Tensor, tp: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tokens, pad = self.attr_en(feats, mask)
        B = ts.shape[0]
        t = torch.randint(0, self.generator.num_steps, (B,), device=self.device)
        attr_emb = self.cond_projector(tokens, t, pad)
        return self.generator._noise_estimation_loss(ts, tp, attr_emb, t)["all"]

    @torch.no_grad()
    def sample_ddim(self, ts_shape: tuple[int, ...], tp: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tokens, pad = self.attr_en(feats, mask)
        B = ts_shape[0]
        x = torch.randn(ts_shape, device=self.device)
        for step in range(self.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=self.device, dtype=torch.long)
            attr_emb = self.cond_projector(tokens, t, pad)
            pred_noise, _ = self.generator.predict_noise(x, tp, attr_emb, t)
            x = self.generator.ddim.reverse(x, pred_noise, t, noise, is_determin=False)
        return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=Path, default=OUT)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    tr_x = np.transpose(tr_x, (0, 2, 1))  # (N, 1, 128)
    va_x = np.load(DATA / "val_ts.npy").astype(np.float32)
    va_x = np.transpose(va_x, (0, 2, 1))

    tr_q = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    va_q = torch.load(QWEN_CACHE / "val.pt", map_location="cpu", weights_only=False)
    qwen_dim = int(tr_q["feats"].shape[-1])
    print(f"Loaded Qwen cache: train={tr_q['feats'].shape}, val={va_q['feats'].shape}", flush=True)

    tp_single = torch.arange(128, dtype=torch.float32)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_x), tr_q["feats"], tr_q["masks"]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(va_x), va_q["feats"], va_q["masks"]),
        batch_size=args.batch_size,
        shuffle=False,
    )

    diff_cfg, cond_cfg = build_configs(device_str)
    model = SynthEXVerbalTSQwen(diff_cfg, cond_cfg, qwen_dim=qwen_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_losses = []
        for xb, fb, mb in tr_loader:
            xb, fb, mb = xb.to(device), fb.to(device), mb.to(device)
            tp = tp_single.to(device).unsqueeze(0).expand(xb.shape[0], -1)
            loss = model.forward_loss(xb, tp, fb, mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.detach()))
        sched.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for xb, fb, mb in va_loader:
                xb, fb, mb = xb.to(device), fb.to(device), mb.to(device)
                tp = tp_single.to(device).unsqueeze(0).expand(xb.shape[0], -1)
                va_losses.append(float(model.forward_loss(xb, tp, fb, mb)))
        va_loss = float(np.mean(va_losses))
        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {"model": model.state_dict(), "qwen_dim": qwen_dim, "diff_cfg": diff_cfg, "cond_cfg": cond_cfg},
                args.out_dir / "best.pt",
            )
        if ep % 5 == 0 or ep == 1:
            print(f"[VerbalTS-Qwen3] epoch {ep:02d}/{args.epochs} train={np.mean(tr_losses):.4f} val={va_loss:.4f}", flush=True)

    # Sample all 4 test splits
    ckpt = torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for split in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
        sp_q = torch.load(QWEN_CACHE / f"{split}.pt", map_location="cpu", weights_only=False)
        feats_all, masks_all = sp_q["feats"], sp_q["masks"]
        gens = []
        for i in range(0, len(feats_all), 128):
            fb = feats_all[i : i + 128].to(device)
            mb = masks_all[i : i + 128].to(device)
            tp = tp_single.to(device).unsqueeze(0).expand(fb.shape[0], -1)
            out = model.sample_ddim((fb.shape[0], 1, 128), tp, fb, mb)
            gens.append(out[:, 0, :].cpu().numpy())
        gen_arr = np.concatenate(gens, axis=0).astype(np.float32)
        np.save(args.out_dir / f"gen_{split}.npy", gen_arr)
        print(f"Sampled {split}: {gen_arr.shape}", flush=True)


if __name__ == "__main__":
    main()
