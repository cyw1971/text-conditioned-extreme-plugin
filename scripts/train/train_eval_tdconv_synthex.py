"""Train and evaluate Baseline 1: TD-Conv (1D Time-Domain Residual Conv Plug-in)
on SynthExt (VerbalTS-Qwen3) across all 4 splits x 3 seeds (0, 7, 42).

Matches SpecEX in frozen host, Qwen3 text conditioning, LSIH intent grounding,
parameter budget (3x 1D Conv + AdaGN + 1D-to-Text cross-attention, d_model=64),
and training objective, but operates purely in the 1D time domain WITHOUT STFT
spectral decoupling or spectral prototype kernels.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
for p in ("src", "scripts", "scripts/train", "scripts/eval", "scripts/archive"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_tcep_bench_v1 import compute_extrinsic_physics
from plugin.lsih import LearnableSemanticIntentHead, build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import N_FRAME
from run_synthex_unified_both import eval_arr
from train_plugin import build_time_event_mask
from train_plugin_qwen_host import SynthEXVerbalTSQwen, cache_qwen_host_latents

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT_DIR = ROOT / "outputs" / "tdconv_baseline"
OUT_JSON = ROOT / "outputs" / "synthex_tdconv_3seed.json"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")
SEEDS = [0, 7, 42]
METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Extreme-Hit", "ACCR-Seg", "Amp-MAE")


class AdaGN1DBlock(nn.Module):
    def __init__(self, c: int, k: int = 5):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c)
        self.conv1 = nn.Conv1d(c, c, kernel_size=k, padding=k // 2)
        self.norm2 = nn.GroupNorm(8, c)
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        self.t_proj = nn.Linear(c, c * 2)

    def forward(self, x: torch.Tensor, t_vec: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.t_proj(t_vec).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = self.conv2(F.silu(h))
        return x + h


class CrossAttn1D(nn.Module):
    def __init__(self, c: int, n_heads: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, n_heads, batch_first=True)

    def forward(self, x: torch.Tensor, txt_h: torch.Tensor, txt_pad: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) -> (B, L, C)
        q = self.norm(x.transpose(1, 2))
        out, _ = self.attn(q, txt_h, txt_h, key_padding_mask=txt_pad, need_weights=False)
        return x + out.transpose(1, 2)


class TDConvPlugin(nn.Module):
    """Lightweight 1D time-domain residual conv plug-in (same LSIH + cross-attn + AdaGN budget, no STFT)."""

    def __init__(self, txt_in_dim: int = 1024, d_model: int = 64, n_steps: int = 50, n_segments: int = 3):
        super().__init__()
        self.d_model = d_model
        self.txt_adapter = nn.Sequential(
            nn.LayerNorm(txt_in_dim),
            nn.Linear(txt_in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.lsih = LearnableSemanticIntentHead(d_model=d_model, mode="segment", n_segments=n_segments, n_frames=N_FRAME)
        self.step_emb = nn.Embedding(n_steps, d_model)
        # Input: [x0_hat, m_time, pos_coord] -> 3 channels
        self.in_conv = nn.Conv1d(3, d_model, kernel_size=5, padding=2)
        self.block1 = AdaGN1DBlock(d_model, k=5)
        self.attn1 = CrossAttn1D(d_model, n_heads=4)
        self.block2 = AdaGN1DBlock(d_model, k=5)
        self.attn2 = CrossAttn1D(d_model, n_heads=4)
        self.block3 = AdaGN1DBlock(d_model, k=3)
        self.out_head = nn.Conv1d(d_model, 2, kernel_size=3, padding=1)  # (erasure_rho, residual_delta)
        self.register_buffer("pos", torch.linspace(-1.0, 1.0, 128).view(1, 1, 128))

    def forward(self, x0_hat: torch.Tensor, t: torch.Tensor, q_feats: torch.Tensor, q_mask: torch.Tensor) -> dict:
        B = x0_hat.shape[0]
        txt_h = self.txt_adapter(q_feats.float())
        txt_pad = ~q_mask
        intent_pred = self.lsih(txt_h, txt_pad)

        # Upsample LSIH frame mask (B, 33) -> time mask (B, 128)
        m_time = F.interpolate(intent_pred["frame_mask"].unsqueeze(1), size=128, mode="linear", align_corners=True)
        g = intent_pred["g_txt_prob"].view(B, 1, 1)
        gate = (m_time * g).clamp(0.0, 1.0)  # (B, 1, 128)

        inp = torch.cat([x0_hat.unsqueeze(1), m_time, self.pos.expand(B, -1, -1)], dim=1)
        t_vec = self.step_emb(t.clamp(0, 49))
        h = self.in_conv(inp)
        h = self.attn1(self.block1(h, t_vec), txt_h, txt_pad)
        h = self.attn2(self.block2(h, t_vec), txt_h, txt_pad)
        h = self.block3(h, t_vec)

        out = self.out_head(h)
        rho = torch.sigmoid(out[:, 0, :])  # (B, 128)
        delta = 4.5 * torch.tanh(out[:, 1, :])  # (B, 128), allows extreme amplitudes
        g_flat = gate[:, 0, :]
        x0_tilde = (1.0 - g_flat * rho) * x0_hat + g_flat * delta
        return {"x0_tilde": x0_tilde, "intent_pred": intent_pred, "gate": g_flat}


@torch.no_grad()
def sample_tdconv(host: SynthEXVerbalTSQwen, plugin: TDConvPlugin, qf_all: torch.Tensor, qm_all: torch.Tensor, device: torch.device, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    gens = []

    for i in range(0, len(qf_all), 128):
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = qf.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(qf, qm)
        x = torch.randn((B, 1, 128), device=device)

        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(x, pred_noise, t)[:, 0, :]

            if step <= 20:
                x0_tilde = plugin(x0_hat, t, qf, qm)["x0_tilde"]
                if step == 0:
                    x = x0_tilde.unsqueeze(1)
                    continue
                ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                x = ddim.reverse(x, eff_noise, t, noise, is_determin=False)
            else:
                x = ddim.reverse(x, pred_noise, t, noise, is_determin=False)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    np.random.seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    if tr_x.ndim == 2:
        tr_x = tr_x[:, :, None]
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)

    vckpt = torch.load(ROOT / "outputs/verbalts_qwen_host/best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"]).to(device)
    host.load_state_dict(vckpt["model"])
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    plugin = TDConvPlugin(txt_in_dim=int(q_tr["feats"].shape[-1]), d_model=64, n_steps=50, n_segments=3).to(device)
    n_params = sum(p.numel() for p in plugin.parameters())
    print(f"TD-Conv params: {n_params:,}", flush=True)

    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), q_tr["feats"], q_tr["masks"], 20, 1, device)
    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    tr_x_flat = tr_x[:, :, 0]

    for ep in range(1, 21):
        plugin.train()
        tot_l = []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b.to(device), t_b.to(device), q_tr["feats"][idx_np].to(device), q_tr["masks"][idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_bg + 0.5 * l_int
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[TD-Conv] ep {ep:02d}/20 loss={np.mean(tot_l):.4f}", flush=True)

    torch.save(plugin.state_dict(), OUT_DIR / "tdconv_plugin.pt")

    summary = {"n_params": n_params}
    for sp in SPLITS:
        qc_te = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gt_sp = np.squeeze(np.load(DATA / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        per_seed = []
        for s in SEEDS:
            arr = sample_tdconv(host, plugin, qc_te["feats"], qc_te["masks"], device, s)
            r = eval_arr(arr, sp, device)
            ex = compute_extrinsic_physics(arr, gt_sp, meta_sp)
            r["Amp-MAE"] = float(ex["Amp-MAE"])
            per_seed.append({m: float(r[m]) for m in METRICS})
        m = {k: float(np.mean([d[k] for d in per_seed])) for k in METRICS}
        sd = {k: float(np.std([d[k] for d in per_seed], ddof=0)) for k in METRICS}
        summary[sp] = {"per_seed": per_seed, "mean": m, "std": sd}
        print(
            f"[{sp:14s}] CTTP={m['CTTP']:.2f}±{sd['CTTP']:.2f} | "
            f"J={m['J-FTSD']:.3f}±{sd['J-FTSD']:.3f} | "
            f"ACCR={m['ACCR-All']:.4f}±{sd['ACCR-All']:.4f} | "
            f"Ext={m['Extreme-Hit']:.3f}±{sd['Extreme-Hit']:.3f} | "
            f"Seg={m['ACCR-Seg']:.3f}±{sd['ACCR-Seg']:.3f} | "
            f"Amp={m['Amp-MAE']:.3f}±{sd['Amp-MAE']:.3f}",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
