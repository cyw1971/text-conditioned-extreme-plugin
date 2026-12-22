"""True w/o f<=1 Freeze ablation (NO spectral band isolation, same 2D injector on ALL 17 STFT bins f=0..16).

Instead of isolating f<=1 (frozen) from f>=2 (edited) or adding an extra low_head,
this variant feeds ALL 17 frequency bins (f=0..16) into the exact same 2D complex-affine
injector and trains/samples without f<=1 freezing.

Evaluates 4 SynthExt splits x 3 seeds (0, 7, 42) + paired r_{f<=1} + E_{f<=1}/GT & E_{f>=2}/GT.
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
from plugin.lsih import build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import N_FRAME, istft_1d, make_hann, stft_1d, zero_edge_imag
from run_synthex_ablation_3seed import sample_ablation
from run_synthex_unified_both import eval_arr
from train_eval_vanilla_tdconv import compute_rf_le1
from train_lsih_kernel_fix import KernelFixLSIHPlugin, compute_kernel_topo_loss
from train_plugin import build_time_event_mask, compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen, cache_qwen_host_latents

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
OUT_DIR = ROOT / "outputs" / "lsih_kernel_fix_wo_freeze_17bin"
OUT_JSON = ROOT / "outputs" / "synthex_wo_freeze_17bin_3seed.json"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")
SEEDS = [0, 7, 42]
METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Extreme-Hit", "ACCR-Seg", "Amp-MAE")


class Unified17BinPlugin(KernelFixLSIHPlugin):
    """Exact same 2D injector architecture operating on ALL 17 STFT bins (f=0..16), NO f<=1 freeze."""

    def __init__(self, *args, bin_std_17: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_freq_all = 17
        # Replace in_conv (takes sr, si, m_seg, f_coord, t_coord = 5 channels) and coords for 17 bins
        c_hid = self.in_conv.out_channels
        self.in_conv = nn.Conv2d(5, c_hid, kernel_size=3, padding=1)
        f_grid = torch.linspace(-1.0, 1.0, self.n_freq_all).view(1, 1, self.n_freq_all, 1).expand(1, 1, self.n_freq_all, N_FRAME)
        t_grid = torch.linspace(-1.0, 1.0, N_FRAME).view(1, 1, 1, N_FRAME).expand(1, 1, self.n_freq_all, N_FRAME)
        self.register_buffer("coords_17", torch.cat([f_grid, t_grid], dim=1))
        self.register_buffer("bin_std_17", bin_std_17.view(1, self.n_freq_all, 1))

    def forward(self, x0_hat: torch.Tensor, t: torch.Tensor, q_feats: torch.Tensor, q_mask: torch.Tensor):
        B = x0_hat.shape[0]
        device = x0_hat.device
        win = make_hann(device, x0_hat.dtype)
        S = stft_1d(x0_hat, win)  # (B, 17, 33)

        txt_h = self.txt_adapter(q_feats.float())
        txt_pad = ~q_mask
        intent_pred = self.lsih(txt_h, txt_pad)

        sr = (S.real / self.bin_std_17).unsqueeze(1)
        si = (S.imag / self.bin_std_17).unsqueeze(1)
        m_seg = intent_pred["frame_mask"].view(B, 1, 1, N_FRAME).expand(-1, 1, self.n_freq_all, -1)
        inp = torch.cat([sr, si, m_seg, self.coords_17.expand(B, -1, -1, -1)], dim=1)

        t_vec = self.step_emb(t.clamp(0, 49))
        feat = self.in_conv(inp)
        feat = self.attn1(self.block1(feat, t_vec), txt_h, txt_pad)
        feat = self.attn2(self.block2(feat, t_vec), txt_h, txt_pad)
        feat = self.block3(feat, t_vec)

        rho = torch.sigmoid(self.erasure_head(feat)).squeeze(1)  # (B, 17, 33)
        f_frm = feat.mean(dim=2)
        addr_scores = self.addr_conv(f_frm).squeeze(1)

        proto_r_ev = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
        proto_i_ev = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
        k_logits_list, seg_meta = [], []
        smasks = intent_pred["seg_frame_masks"]
        for s in range(self.n_segments):
            sm_b = smasks[s].unsqueeze(0).expand(B, -1) if smasks.ndim == 2 else smasks[:, s, :]
            sr_k, si_k, kl, wk, dt_s, gm_s, ac_s, _ = self._stamp_one_kfix(
                f_frm, addr_scores, sm_b,
                intent_pred["active_prob"][:, s],
                intent_pred["regime_probs"][:, s, :],
                intent_pred["pol_prob"][:, s],
                B, device,
                reg_logits=intent_pred["regime_logits"][:, s, :],
                win=win,
            )
            proto_r_ev = proto_r_ev + sr_k
            proto_i_ev = proto_i_ev + si_k
            k_logits_list.append(kl)
            seg_meta.append({"w_k": wk, "dt": dt_s, "gamma": gm_s, "act": ac_s, "sr": sr_k, "si": si_k})

        z_low = torch.zeros(B, 2, N_FRAME, device=device)
        proto_r = torch.cat([z_low, proto_r_ev], dim=1)
        proto_i = torch.cat([z_low, proto_i_ev], dim=1)

        res = self.res_head(feat)  # (B, 2, 17, 33)
        res_r = 0.5 * torch.tanh(res[:, 0]) * self.bin_std_17
        res_i = 0.5 * torch.tanh(res[:, 1]) * self.bin_std_17

        # Shared 2D complex-affine edit across ALL 17 bins (NO f<=1 freeze!)
        g = intent_pred["g_txt_prob"].view(B, 1, 1)
        M_ev = intent_pred["frame_mask"].view(B, 1, N_FRAME)
        gate_map = g * M_ev

        Y_r = (1.0 - gate_map * rho) * S.real + gate_map * (proto_r + res_r)
        Y_i = zero_edge_imag((1.0 - gate_map * rho) * S.imag + gate_map * (proto_i + res_i))
        Y = torch.complex(Y_r, Y_i)
        return {
            "x0_tilde": istft_1d(Y, win),
            "Y": Y,
            "intent_pred": intent_pred,
            "k_logits": torch.stack(k_logits_list, dim=1),
            "seg_meta": seg_meta,
        }


@torch.no_grad()
def sample_unified_17bin(host, plugin: Unified17BinPlugin, qf_all, qm_all, device, seed: int) -> np.ndarray:
    """Inference using ALL 17 edited bins (f=0..16) from plugin, NO f<=1 freeze."""
    torch.manual_seed(seed)
    host.eval(); plugin.eval()
    plugin.gain_mode = "thresh"; plugin.tau_ext = 0.35; plugin.tau_sub = 0.35
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)
    gens = []
    for i in range(0, len(qf_all), 128):
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = qf.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(qf, qm)
        x = torch.randn((B, 1, 128), device=device)
        E_prev = None
        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pn, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(x, pn, t)[:, 0, :]
            if step <= 20:
                out = plugin(x0_hat, t, qf, qm)
                ip = out["intent_pred"]
                smasks = ip["seg_frame_masks"]
                rp = ip["regime_probs"]
                is_ext_seg = (rp[:, :, 2] >= 0.35).float() * ip["active_prob"]
                is_sub_seg = ((rp[:, :, 1] >= 0.35) & (rp[:, :, 2] < 0.35)).float() * ip["active_prob"]
                ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                g_b = ip["g_txt_prob"].view(B, 1)
                lock_mask = torch.maximum(
                    (ext_f >= 0.3).float() * float(step <= 4),
                    (sub_f >= 0.3).float() * float(step <= 1),
                ).unsqueeze(1)
                M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)
                S_hat = stft_1d(x0_hat, win)
                E_cur = out["Y"]  # ALL 17 bins!
                E_all = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                Y_full = M_spec * E_all + (1.0 - M_spec) * S_hat
                Y_full = torch.complex(Y_full.real, zero_edge_imag(Y_full.imag))
                x0_tilde = istft_1d(Y_full, win)
                E_prev = Y_full
                if step == 0:
                    x = x0_tilde.unsqueeze(1)
                    continue
                ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                x = ddim.reverse(x, eff_noise, t, noise, is_determin=False)
            else:
                x = ddim.reverse(x, pn, t, noise, is_determin=False)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); np.random.seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    if tr_x.ndim == 2:
        tr_x = tr_x[:, :, None]
    tr_x_flat = tr_x[:, :, 0]
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")

    vckpt = torch.load(ROOT / "outputs/verbalts_qwen_host/best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"]).to(device)
    host.load_state_dict(vckpt["model"]); host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # Compute 17-bin std directly on full training series
    win = make_hann(device)
    with torch.no_grad():
        S_tr_all = stft_1d(torch.from_numpy(tr_x_flat[:4096]).to(device), win)
        bin_std_17 = S_tr_all.abs().std(dim=(0, 2)).clamp_min(1e-3)
    bs_15 = compute_bin_std(tr_meta["r_gt"], device)

    plugin = Unified17BinPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"],
        kernel_pol=knpz["polarity"], kernel_topo=knpz["topo"], bin_std=bs_15,
        bin_std_17=bin_std_17,
        txt_in_dim=int(q_tr["feats"].shape[-1]), d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    print(f"Unified17BinPlugin params: {sum(p.numel() for p in plugin.parameters()):,}", flush=True)

    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), q_tr["feats"], q_tr["masks"], 20, 1, device)
    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)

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
            l_topo = compute_kernel_topo_loss(out["k_logits"], plugin.kernel_topo, tr_meta, idx_np, device)
            x0_tilde = out["x0_tilde"]
            # Unconstrained waveform L2+L1 and full-17-bin STFT loss (NO f<=1 freeze)
            l_wav = F.l1_loss(x0_tilde, x0_gt) + 0.5 * F.mse_loss(x0_tilde, x0_gt)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            S_gt = stft_1d(x0_gt, win)
            Y_all = out["Y"]
            l_spec = ((Y_all.real - S_gt.real).abs().mean() + (Y_all.imag - S_gt.imag).abs().mean() + (Y_all.abs() - S_gt.abs()).abs().mean())
            loss = l_wav + 0.5 * l_diff + 0.5 * l_spec + 0.5 * l_int + 0.5 * l_topo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[Unified17] ep {ep:02d}/20 loss={np.mean(tot_l):.4f}", flush=True)

    torch.save(plugin.state_dict(), OUT_DIR / "plugin.pt")
    plugin.eval()

    summary = {}
    for sp in SPLITS:
        qc_te = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gt_sp = np.squeeze(np.load(DATA / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        per_seed = []
        r_f_le1 = None
        e_lf_ratio = None
        e_hf_ratio = None
        for s in SEEDS:
            arr = sample_unified_17bin(host, plugin, qc_te["feats"], qc_te["masks"], device, s)
            r = eval_arr(arr, sp, device)
            ex = compute_extrinsic_physics(arr, gt_sp, meta_sp)
            r["Amp-MAE"] = float(ex["Amp-MAE"])
            per_seed.append({m: float(r[m]) for m in METRICS})
            if s == 0:
                arr_h = sample_ablation(host, plugin, qc_te["feats"], qc_te["masks"], device, "host", 0)
                r_f_le1 = compute_rf_le1(arr, arr_h, device)
                with torch.no_grad():
                    S_g = stft_1d(torch.from_numpy(arr).to(device), win)
                    S_t = stft_1d(torch.from_numpy(gt_sp).to(device), win)
                    e_lf_ratio = float((S_g[:, :2].abs() ** 2).mean() / (S_t[:, :2].abs() ** 2).mean())
                    e_hf_ratio = float((S_g[:, 2:].abs() ** 2).mean() / (S_t[:, 2:].abs() ** 2).mean())
        m = {k: float(np.mean([d[k] for d in per_seed])) for k in METRICS}
        sd = {k: float(np.std([d[k] for d in per_seed], ddof=0)) for k in METRICS}
        summary[sp] = {"per_seed": per_seed, "mean": m, "std": sd, "r_f_le1": r_f_le1, "E_lf_gt": e_lf_ratio, "E_hf_gt": e_hf_ratio}
        print(
            f"[{sp:14s}] CTTP={m['CTTP']:.2f}±{sd['CTTP']:.2f} | J={m['J-FTSD']:.3f}±{sd['J-FTSD']:.3f} | "
            f"ACCR={m['ACCR-All']:.4f}±{sd['ACCR-All']:.4f} | Ext={m['Extreme-Hit']:.3f}±{sd['Extreme-Hit']:.3f} | "
            f"Seg={m['ACCR-Seg']:.3f}±{sd['ACCR-Seg']:.3f} | Amp={m['Amp-MAE']:.3f}±{sd['Amp-MAE']:.3f} | "
            f"r_f<=1={r_f_le1:.3f} | E_lf/GT={e_lf_ratio:.3f} | E_hf/GT={e_hf_ratio:.3f}",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
