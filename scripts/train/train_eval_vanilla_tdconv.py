"""Train and evaluate Vanilla TD-Conv (standard 1D time-domain residual conv plug-in
WITHOUT SpecEX's LSIH intent head and WITHOUT SpecEX's AWFG multi-step closed-loop write-back)
on SynthExt (VerbalTS + T2S, 4 splits x 3 seeds), AND measure paired host low-frequency
background correlation r_{f<=1} vs. SpecEX under identical noise seeds.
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
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_synthex_ablation_3seed import sample_ablation
from run_synthex_unified_both import eval_arr
from train_eval_tdconv_synthex import AdaGN1DBlock, CrossAttn1D
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen, cache_qwen_host_latents

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT_JSON = ROOT / "outputs" / "synthex_vanilla_tdconv_3seed.json"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")
SEEDS = [0, 7, 42]
METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Extreme-Hit", "ACCR-Seg", "Amp-MAE")


class VanillaTDConvPlugin(nn.Module):
    """Standard 1D Time-Domain Residual Conv Plug-in (NO LSIH, NO STFT, NO AWFG)."""

    def __init__(self, txt_in_dim: int = 1024, d_model: int = 64, n_steps: int = 50):
        super().__init__()
        self.txt_adapter = nn.Sequential(
            nn.LayerNorm(txt_in_dim),
            nn.Linear(txt_in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.step_emb = nn.Embedding(n_steps, d_model)
        self.in_conv = nn.Conv1d(2, d_model, kernel_size=5, padding=2)
        self.block1 = AdaGN1DBlock(d_model, k=5)
        self.attn1 = CrossAttn1D(d_model, n_heads=4)
        self.block2 = AdaGN1DBlock(d_model, k=5)
        self.attn2 = CrossAttn1D(d_model, n_heads=4)
        self.block3 = AdaGN1DBlock(d_model, k=3)
        self.out_head = nn.Conv1d(d_model, 1, kernel_size=3, padding=1)
        self.register_buffer("pos", torch.linspace(-1.0, 1.0, 128).view(1, 1, 128))

    def forward(self, x0_hat: torch.Tensor, t: torch.Tensor, q_feats: torch.Tensor, q_mask: torch.Tensor) -> torch.Tensor:
        B = x0_hat.shape[0]
        txt_h = self.txt_adapter(q_feats.float())
        txt_pad = ~q_mask
        inp = torch.cat([x0_hat.unsqueeze(1), self.pos.expand(B, -1, -1)], dim=1)
        t_vec = self.step_emb(t.clamp(0, 49))
        h = self.in_conv(inp)
        h = self.attn1(self.block1(h, t_vec), txt_h, txt_pad)
        h = self.attn2(self.block2(h, t_vec), txt_h, txt_pad)
        h = self.block3(h, t_vec)
        delta = 4.5 * torch.tanh(self.out_head(h).squeeze(1))
        return x0_hat + delta


@torch.no_grad()
def compute_rf_le1(arr_edit: np.ndarray, arr_host: np.ndarray, device: torch.device) -> float:
    """Paired Pearson correlation of low-frequency (f<=1) component vs. frozen host."""
    win = make_hann(device)
    se = stft_1d(torch.from_numpy(arr_edit).to(device), win)
    sh = stft_1d(torch.from_numpy(arr_host).to(device), win)
    ze = torch.zeros_like(se[:, 2:, :])
    bg_e = istft_1d(torch.complex(torch.cat([se[:, :2, :].real, ze.real], dim=1), zero_edge_imag(torch.cat([se[:, :2, :].imag, ze.imag], dim=1))), win).cpu().numpy()
    bg_h = istft_1d(torch.complex(torch.cat([sh[:, :2, :].real, ze.real], dim=1), zero_edge_imag(torch.cat([sh[:, :2, :].imag, ze.imag], dim=1))), win).cpu().numpy()
    corrs = []
    for a, b in zip(bg_e, bg_h):
        if np.std(a) > 1e-6 and np.std(b) > 1e-6:
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(corrs))


@torch.no_grad()
def sample_vanilla_tdconv(host: SynthEXVerbalTSQwen, plugin: VanillaTDConvPlugin, qf_all: torch.Tensor, qm_all: torch.Tensor, device: torch.device, seed: int) -> np.ndarray:
    """Apply Vanilla TD-Conv at the final step (no AWFG closed-loop write-back)."""
    torch.manual_seed(seed)
    host.eval(); plugin.eval()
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
            pn, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            if step == 0:
                x0_hat = ddim.predict_x0(x, pn, t)[:, 0, :]
                x0_tilde = plugin(x0_hat, t, qf, qm)
                x = x0_tilde.unsqueeze(1)
            else:
                x = ddim.reverse(x, pn, t, noise, is_determin=False)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); np.random.seed(0)

    tr_x = np.squeeze(np.load(DATA / "train_ts.npy")).astype(np.float32)
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)

    vckpt = torch.load(ROOT / "outputs/verbalts_qwen_host/best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"]).to(device)
    host.load_state_dict(vckpt["model"]); host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    plugin = VanillaTDConvPlugin(txt_in_dim=int(q_tr["feats"].shape[-1]), d_model=64, n_steps=50).to(device)
    print(f"Vanilla TD-Conv params: {sum(p.numel() for p in plugin.parameters()):,}", flush=True)

    # Standard L1 + L2 waveform training loss (no LSIH, no STFT, no spectral loss)
    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, tr_x[:, None, :], q_tr["feats"], q_tr["masks"], 20, 1, device)
    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)

    for ep in range(1, 21):
        plugin.train()
        tot_l = []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x[idx_np]).to(device)
            x0_tilde = plugin(xh_b.to(device), t_b.to(device), q_tr["feats"][idx_np].to(device), q_tr["masks"][idx_np].to(device))
            loss = F.l1_loss(x0_tilde, x0_gt) + 0.5 * F.mse_loss(x0_tilde, x0_gt)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
            tot_l.append(float(loss.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Vanilla TD-Conv] ep {ep:02d}/20 loss={np.mean(tot_l):.4f}", flush=True)

    # Also load SpecEX to compare r_{f<=1} on test_extreme (seed 0)
    knpz = np.load(ROOT / "outputs/spectral_kernels/unit_kernels_15x9.npz")
    vplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"],
        kernel_pol=knpz["polarity"], kernel_topo=knpz["topo"],
        bin_std=compute_bin_std(tr_meta["r_gt"], device),
        txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    vplug.load_state_dict(torch.load(ROOT / "outputs/lsih_kernel_fix/lsih_kfix.pt", map_location=device, weights_only=False)); vplug.eval()

    summary = {}
    for sp in SPLITS:
        qc_te = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gt_sp = np.squeeze(np.load(DATA / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        per_seed = []
        r_td_list, r_sp_list = [], []
        for s in SEEDS:
            arr_td = sample_vanilla_tdconv(host, plugin, qc_te["feats"], qc_te["masks"], device, s)
            r = eval_arr(arr_td, sp, device)
            ex = compute_extrinsic_physics(arr_td, gt_sp, meta_sp)
            r["Amp-MAE"] = float(ex["Amp-MAE"])
            per_seed.append({m: float(r[m]) for m in METRICS})
            if s == 0:
                arr_h = sample_ablation(host, vplug, qc_te["feats"], qc_te["masks"], device, "host", 0)
                arr_sp = sample_ablation(host, vplug, qc_te["feats"], qc_te["masks"], device, "wo_f_freeze", 0)
                r_td_list.append(compute_rf_le1(arr_td, arr_h, device))
                r_sp_list.append(compute_rf_le1(arr_sp, arr_h, device))
        m = {k: float(np.mean([d[k] for d in per_seed])) for k in METRICS}
        sd = {k: float(np.std([d[k] for d in per_seed], ddof=0)) for k in METRICS}
        summary[sp] = {"per_seed": per_seed, "mean": m, "std": sd, "r_f_le1_tdconv": r_td_list[0], "r_f_le1_specex": r_sp_list[0]}
        print(
            f"[{sp:14s}] CTTP={m['CTTP']:.2f}±{sd['CTTP']:.2f} | J={m['J-FTSD']:.3f}±{sd['J-FTSD']:.3f} | "
            f"ACCR={m['ACCR-All']:.4f}±{sd['ACCR-All']:.4f} | Ext={m['Extreme-Hit']:.3f}±{sd['Extreme-Hit']:.3f} | "
            f"Seg={m['ACCR-Seg']:.3f}±{sd['ACCR-Seg']:.3f} | Amp={m['Amp-MAE']:.3f}±{sd['Amp-MAE']:.3f} | "
            f"r_f<=1: TD={r_td_list[0]:.3f} vs SpecEX={r_sp_list[0]:.3f}",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
