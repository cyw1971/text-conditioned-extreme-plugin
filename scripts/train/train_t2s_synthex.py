"""Train official T2S (LA-VAE + RectifiedFlow DiT) on Synth-EX with ConTSG-style pooled Qwen3 (1024->128)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
sys.path.insert(0, str(T2S_DIR))
sys.path.insert(0, str(ROOT / "src"))

from model.backbone.rectified_flow import RectifiedFlow  # noqa: E402
try:
    import timm  # noqa: F401
except ModuleNotFoundError:
    import types
    import torch.nn.functional as _F

    class _CompatAttention(nn.Module):
        def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            out = _F.scaled_dot_product_attention(q, k, v)
            return self.proj(out.transpose(1, 2).reshape(B, N, C))

    class _CompatMlp(nn.Module):
        def __init__(self, in_features: int, hidden_features: int, act_layer=nn.GELU, drop: float = 0.0):
            super().__init__()
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = act_layer()
            self.fc2 = nn.Linear(hidden_features, in_features)
            self.drop = nn.Dropout(drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

    _m_vit = types.ModuleType("timm.models.vision_transformer")
    _m_vit.PatchEmbed = nn.Identity
    _m_vit.Attention = _CompatAttention
    _m_vit.Mlp = _CompatMlp
    _m_models = types.ModuleType("timm.models")
    _m_models.vision_transformer = _m_vit
    _m_timm = types.ModuleType("timm")
    _m_timm.models = _m_models
    sys.modules["timm"] = _m_timm
    sys.modules["timm.models"] = _m_models
    sys.modules["timm.models.vision_transformer"] = _m_vit

from model.denoiser.transformer import Transformer as T2SDiT  # noqa: E402
from model.pretrained.vqvae import vqvae as T2SVQVAE  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT = ROOT / "outputs" / "t2s_qwen_host"


def load_pooled_qwen(split: str) -> torch.Tensor:
    """ConTSG-style sentence-level 1024-dim pooled Qwen3 embedding."""
    d = torch.load(QWEN_CACHE / f"{split}.pt", map_location="cpu", weights_only=False)
    feats = d["feats"].float()  # (N, 40, 1024)
    masks = d["masks"].float().unsqueeze(-1)  # (N, 40, 1)
    pooled = (feats * masks).sum(dim=1) / masks.sum(dim=1).clamp_min(1.0)
    return pooled  # (N, 1024)


class T2SWithQwenProj(nn.Module):
    def __init__(self, qwen_dim: int = 1024, d_model: int = 128):
        super().__init__()
        self.dit = T2SDiT()
        self.text_proj = nn.Sequential(
            nn.LayerNorm(qwen_dim),
            nn.Linear(qwen_dim, d_model),
        )

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, text_vec: torch.Tensor | None) -> torch.Tensor:
        c_txt = self.text_proj(text_vec) if text_vec is not None else None
        return self.dit(input=z_t, t=t, text_input=c_txt)


def train_lavae(tr_x: np.ndarray, va_x: np.ndarray, device: torch.device, epochs: int = 30) -> T2SVQVAE:
    cfg = SimpleNamespace(
        block_hidden_size=128,
        num_residual_layers=2,
        res_hidden_size=64,
        embedding_dim=64,
    )
    ae = T2SVQVAE(cfg).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x)), batch_size=128, shuffle=True)
    va_t = torch.from_numpy(va_x).to(device)

    best_val = float("inf")
    for ep in range(1, epochs + 1):
        ae.train()
        tr_rec = []
        for (xb,) in tr_loader:
            xb = xb.to(device)
            z, before = ae.encoder(xb)
            recon, after = ae.decoder(z, length=xb.shape[-1])
            l_rec = F.mse_loss(recon, xb)
            l_cross = F.mse_loss(before, after)
            loss = l_rec + l_cross
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_rec.append(float(l_rec.detach()))
        sched.step()
        ae.eval()
        with torch.no_grad():
            z_v, _ = ae.encoder(va_t)
            rec_v, _ = ae.decoder(z_v, length=va_t.shape[-1])
            va_rec = float(F.mse_loss(rec_v, va_t))
        if va_rec < best_val:
            best_val = va_rec
            torch.save(ae.state_dict(), OUT / "lavae.pt")
        if ep % 10 == 0 or ep == 1:
            print(f"[LA-VAE] epoch {ep:02d}/{epochs} tr_mse={np.mean(tr_rec):.5f} va_mse={va_rec:.5f}", flush=True)
    ae.load_state_dict(torch.load(OUT / "lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    return ae


@torch.no_grad()
def encode_latents(ae: T2SVQVAE, x: np.ndarray, device: torch.device) -> torch.Tensor:
    outs = []
    for i in range(0, len(x), 256):
        xb = torch.from_numpy(x[i : i + 256]).to(device)
        z, _ = ae.encoder(xb)  # (B, 64, 30) - matches T2SDiT input & output
        outs.append(z.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def sample_t2s_rf(
    model: T2SWithQwenProj,
    ae: T2SVQVAE,
    text_vecs: torch.Tensor,
    steps: int,
    cfg_scale: float,
    device: torch.device,
    seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    rf = RectifiedFlow()
    model.eval()
    ae.eval()
    gens = []
    for i in range(0, len(text_vecs), 128):
        emb = text_vecs[i : i + 128].to(device)
        B = emb.shape[0]
        z_t = torch.randn((B, 64, 30), device=device)
        for j in range(steps):
            t_val = j / float(steps)
            t = torch.full((B,), t_val, device=device)
            v_uncond = model(z_t, t, None)
            v_cond = model(z_t, t, emb)
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
            z_t = rf.euler(z_t, v, 1.0 / steps)
        # Decode latent (B, 64, 30) -> (B, 128)
        x_dec, _ = ae.decoder(z_t, length=128)
        if x_dec.ndim == 1:
            x_dec = x_dec.unsqueeze(0)
        gens.append(x_dec.cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae_epochs", type=int, default=30)
    parser.add_argument("--dit_epochs", type=int, default=80)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_x = np.load(DATA / "train_ts.npy")[:, :, 0].astype(np.float32)
    va_x = np.load(DATA / "val_ts.npy")[:, :, 0].astype(np.float32)

    lavae_pt = OUT / "lavae.pt"
    if lavae_pt.is_file():
        cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
        ae = T2SVQVAE(cfg).to(device)
        ae.load_state_dict(torch.load(lavae_pt, map_location=device, weights_only=False))
        ae.eval()
        print("Loaded cached LA-VAE:", lavae_pt, flush=True)
    else:
        ae = train_lavae(tr_x, va_x, device, epochs=args.vae_epochs)
    for p in ae.parameters():
        p.requires_grad_(False)

    tr_z = encode_latents(ae, tr_x, device)
    va_z = encode_latents(ae, va_x, device)
    tr_emb = load_pooled_qwen("train")
    va_emb = load_pooled_qwen("val")
    print(f"Latents: train={tr_z.shape}, val={va_z.shape}; Qwen pooled={tr_emb.shape}", flush=True)

    model = T2SWithQwenProj(qwen_dim=tr_emb.shape[-1], d_model=128).to(device)
    rf = RectifiedFlow()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.dit_epochs)
    tr_loader = DataLoader(TensorDataset(tr_z, tr_emb), batch_size=128, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_z, va_emb), batch_size=128, shuffle=False)

    best_val = float("inf")
    for ep in range(1, args.dit_epochs + 1):
        model.train()
        tr_losses = []
        for zb, eb in tr_loader:
            zb, eb = zb.to(device), eb.to(device)
            t = torch.round(torch.rand(zb.size(0), device=device) * args.steps) / args.steps
            z_t, z_0 = rf.create_flow(zb, t)
            v_gt = zb - z_0
            if torch.rand(1).item() < 0.3:
                eb_in = None
            else:
                eb_in = eb
            v_pred = model(z_t, t, eb_in)
            loss = rf.loss(v_pred, v_gt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.detach()))
        sched.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for zb, eb in va_loader:
                zb, eb = zb.to(device), eb.to(device)
                t = torch.round(torch.rand(zb.size(0), device=device) * args.steps) / args.steps
                z_t, z_0 = rf.create_flow(zb, t)
                va_losses.append(float(rf.loss(model(z_t, t, eb), zb - z_0)))
        vl = float(np.mean(va_losses))
        if vl < best_val:
            best_val = vl
            torch.save({"model": model.state_dict(), "cfg_scale": args.cfg_scale, "steps": args.steps}, OUT / "best_dit.pt")
        if ep % 10 == 0 or ep == 1:
            print(f"[T2S-DiT] epoch {ep:02d}/{args.dit_epochs} train={np.mean(tr_losses):.4f} val={vl:.4f}", flush=True)

    # Sample all 4 test splits
    ckpt = torch.load(OUT / "best_dit.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    for sp in ("test_id", "test_extreme", "test_morph_sub", "test_cf"):
        sp_emb = load_pooled_qwen(sp)
        gen = sample_t2s_rf(model, ae, sp_emb, steps=args.steps, cfg_scale=args.cfg_scale, device=device, seed=0)
        np.save(OUT / f"gen_{sp}.npy", gen)
        print(f"Sampled T2S {sp}: {gen.shape}", flush=True)


if __name__ == "__main__":
    main()
