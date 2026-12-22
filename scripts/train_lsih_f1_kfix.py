"""Standalone f>=1 (freeze DC f=0 only) + KernelFix (post-mix renorm + l_topo) experiment on Synth-EX.

Does NOT modify any existing f>=2 files or checkpoints!
Saves:
  - outputs/spectral_kernels_f1/unit_kernels_16x9.npz
  - outputs/lsih_f1_kfix/lsih_f1_kfix.pt
  - outputs/lsih_f1_kfix/results.json
  - outputs/showcase_figures/fig_kernel_composition_f1.png
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_spectral_kernels import kshape_numpy  # noqa: E402
from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from plugin.affine_learner import FullResCrossAttn2D, TFConvBlock  # noqa: E402
from plugin.lsih import LearnableSemanticIntentHead, build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FFT, N_FRAME, N_FREQ, istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from synthex.generator import THETA_EXT, THETA_VIS  # noqa: E402
from train_lsih_kernel_fix import compute_kernel_topo_loss  # noqa: E402
from train_plugin import build_time_event_mask  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
K_OUT = ROOT / "outputs" / "spectral_kernels_f1"
OUT = ROOT / "outputs" / "lsih_f1_kfix"
FIG_OUT = ROOT / "outputs" / "showcase_figures"
TOPO_NAMES = {1: "Sharp Impulse", 2: "Skewed Surge", 3: "Double Peaks", 4: "Flat Plateau"}
W_LOC = 9
HALF_W = W_LOC // 2
F_START = 1  # Freeze ONLY global DC (f=0); edit f=1..16 (16 bins)!
N_FREQ_EV = N_FREQ - F_START  # 16


def build_f1_kernels(tr_meta: dict, out_npz: Path, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if out_npz.is_file():
        z = np.load(out_npz)
        return z["kernels_real"], z["kernels_imag"], z["topo"], z["polarity"]
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    win = make_hann(torch.device("cpu"))
    r_gt = tr_meta["r_gt"].astype(np.float32)
    valid, centers, topos, pols, amps = tr_meta["ev_valid"], tr_meta["ev_center"], tr_meta["ev_topology"], tr_meta["ev_polarity"], tr_meta["ev_amp"]

    kr_list, ki_list, kt_list, kp_list = [], [], [], []
    for topo in (1, 2, 3, 4):
        for pol in (1, -1):
            patches = []
            for i in range(len(r_gt)):
                for j in range(valid.shape[1]):
                    if valid[i, j] and int(topos[i, j]) == topo and int(pols[i, j]) == pol and abs(float(amps[i, j])) > 0.45:
                        c = int(centers[i, j])
                        if 20 <= c <= 107:
                            p = r_gt[i, c - 16 : c + 17].copy()
                            p = p / max(abs(p).max(), 1e-4)
                            patches.append(p)
            X = np.stack(patches, axis=0)
            bary = kshape_numpy(X, k=2, n_iter=25, max_shift=4, seed=0)
            for c_wav in bary:
                cv = torch.zeros((1, 128), dtype=torch.float32)
                cv[0, 64 - 16 : 64 + 17] = torch.from_numpy(c_wav.astype(np.float32))
                S = stft_1d(cv, win)
                k_ev = S[0, F_START:, 16 - HALF_W : 16 + HALF_W + 1].clone()
                # Unit peak normalize under ISTFT(f=1..16)
                canvas = torch.zeros(1, N_FREQ, N_FRAME, dtype=torch.complex64)
                canvas[0, F_START:, 16 - HALF_W : 16 + HALF_W + 1] = k_ev
                pk = float(istft_1d(canvas, win).abs().max().clamp_min(1e-6))
                k_ev = k_ev / pk
                kr_list.append(k_ev.real.numpy())
                ki_list.append(k_ev.imag.numpy())
                kt_list.append(topo)
                kp_list.append(pol)

    kr, ki = np.stack(kr_list, axis=0).astype(np.float32), np.stack(ki_list, axis=0).astype(np.float32)
    kt, kp = np.array(kt_list, dtype=np.int64), np.array(kp_list, dtype=np.int64)
    np.savez(out_npz, kernels_real=kr, kernels_imag=ki, topo=kt, polarity=kp)
    print(f"Built f>=1 kernels: {kr.shape} -> {out_npz}", flush=True)
    return kr, ki, kt, kp


def compute_bin_std_f1(r_gt: np.ndarray, device: torch.device) -> np.ndarray:
    specs = []
    for i in range(0, min(len(r_gt), 4000), 256):
        S = stft_1d(torch.from_numpy(r_gt[i : i + 256].astype(np.float32)).to(device))[:, F_START:, :]
        specs.append(S.real.cpu()); specs.append(S.imag.cpu())
    return torch.cat(specs, dim=0).std(dim=(0, 2)).clamp_min(1e-3).numpy()


class LSIHF1KernelFixPlugin(nn.Module):
    """Unified STFT plugin editing f=1..16 (16 bins), freezing ONLY DC f=0, with renorm + l_topo."""

    def __init__(self, kr, ki, k_topo, k_pol, bin_std, txt_in_dim=1024, d_model=64, n_steps=50, n_segments=3):
        super().__init__()
        self.d_model = d_model
        self.n_segments = n_segments
        self.n_freq_ev = N_FREQ_EV  # 16
        self.n_kernels = kr.shape[0]
        self.w_loc = kr.shape[-1]
        self.gain_mode = "thresh"
        self.tau_ext = 0.35
        self.tau_sub = 0.35

        self.register_buffer("kernels_r", torch.from_numpy(kr.astype(np.float32)))
        self.register_buffer("kernels_i", torch.from_numpy(ki.astype(np.float32)))
        self.register_buffer("kernel_topo", torch.from_numpy(k_topo.astype(np.int64)))
        self.register_buffer("kernel_pol", torch.from_numpy(k_pol.astype(np.int64)))
        self.register_buffer("bin_std", torch.from_numpy(bin_std.astype(np.float32)).view(1, self.n_freq_ev, 1))
        self.register_buffer("f_idx", torch.arange(F_START, N_FREQ, dtype=torch.float32).view(1, self.n_freq_ev, 1))

        f_coord = torch.linspace(-1.0, 1.0, self.n_freq_ev).view(1, 1, self.n_freq_ev, 1).expand(1, 1, self.n_freq_ev, N_FRAME)
        t_coord = torch.linspace(-1.0, 1.0, N_FRAME).view(1, 1, 1, N_FRAME).expand(1, 1, self.n_freq_ev, N_FRAME)
        self.register_buffer("coords", torch.cat([f_coord, t_coord], dim=1))

        self.txt_adapter = nn.Sequential(nn.Linear(txt_in_dim, 256), nn.LayerNorm(256), nn.LeakyReLU(0.2), nn.Linear(256, d_model))
        self.lsih = LearnableSemanticIntentHead(d_model=d_model, mode="segment", n_segments=n_segments, n_frames=N_FRAME)
        self.step_emb = nn.Sequential(nn.Embedding(n_steps, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        # Input channels: sr(1) + si(1) + dc(1) + m_seg(1) + coords(2) = 6
        self.in_conv = nn.Conv2d(6, d_model, kernel_size=3, padding=1)
        self.block1 = TFConvBlock(d_model, d_model)
        self.attn1 = FullResCrossAttn2D(d_model, d_model, n_heads=4)
        self.block2 = TFConvBlock(d_model, d_model)
        self.attn2 = FullResCrossAttn2D(d_model, d_model, n_heads=4)
        self.block3 = TFConvBlock(d_model, d_model)

        self.erasure_head = nn.Conv2d(d_model, 1, kernel_size=1)
        nn.init.zeros_(self.erasure_head.weight); nn.init.constant_(self.erasure_head.bias, -2.5)
        self.addr_conv = nn.Conv1d(d_model, 1, kernel_size=3, padding=1)
        self.seg_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.kernel_logits = nn.Linear(d_model, self.n_kernels)
        self.phase_head = nn.Linear(d_model, 1)
        self.gain_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.phase_head.weight); nn.init.zeros_(self.phase_head.bias)
        self.res_head = nn.Conv2d(d_model, 2, kernel_size=1)
        nn.init.zeros_(self.res_head.weight); nn.init.zeros_(self.res_head.bias)

    def _gain(self, z, rp):
        g_sub = THETA_VIS + (THETA_EXT - 0.10 - THETA_VIS) * torch.sigmoid(z)
        g_ext = THETA_EXT + 0.15 + F.softplus(z)
        if self.training or self.gain_mode == "soft":
            return rp[:, 1] * g_sub + rp[:, 2] * g_ext
        p_sub, p_ext = rp[:, 1], rp[:, 2]
        soft_v = p_sub * g_sub + p_ext * g_ext
        out = torch.where(p_sub >= self.tau_sub, g_sub, soft_v)
        return torch.where(p_ext >= self.tau_ext, g_ext, out)

    def forward(self, x0_hat, t, qf, qm):
        B, device = x0_hat.shape[0], x0_hat.device
        win = make_hann(device, x0_hat.dtype)
        S = stft_1d(x0_hat, win)
        S_ev = S[:, F_START:, :]  # (B, 16, 33)

        txt_h = self.txt_adapter(qf.float())
        txt_pad = ~qm
        ip = self.lsih(txt_h, txt_pad)

        dc = S[:, 0:1, :].real.unsqueeze(2).expand(-1, -1, self.n_freq_ev, -1) / 3.0
        sr = (S_ev.real / self.bin_std).unsqueeze(1)
        si = (S_ev.imag / self.bin_std).unsqueeze(1)
        m_seg = ip["frame_mask"].view(B, 1, 1, N_FRAME).expand(-1, 1, self.n_freq_ev, -1)
        inp = torch.cat([sr, si, dc, m_seg, self.coords.expand(B, -1, -1, -1)], dim=1)

        t_vec = self.step_emb(t.clamp(0, 49))
        feat = self.in_conv(inp)
        feat = self.attn1(self.block1(feat, t_vec), txt_h, txt_pad)
        feat = self.attn2(self.block2(feat, t_vec), txt_h, txt_pad)
        feat = self.block3(feat, t_vec)

        rho = torch.sigmoid(self.erasure_head(feat)).squeeze(1)
        f_frm = feat.mean(dim=2)
        addr_scores = self.addr_conv(f_frm).squeeze(1)

        hw = self.w_loc // 2
        proto_r = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
        proto_i = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
        k_logits_list, seg_meta = [], []
        smasks = ip["seg_frame_masks"]
        for s in range(self.n_segments):
            sm_b = smasks[s].unsqueeze(0).expand(B, -1)
            logits = addr_scores + torch.log(sm_b.clamp_min(1e-4))
            p_tau = F.softmax(logits / 0.20, dim=-1) if self.training else F.one_hot(logits.argmax(-1), num_classes=N_FRAME).to(logits.dtype)
            h_s = self.seg_mlp((f_frm * p_tau.unsqueeze(1)).sum(dim=-1))
            kl = self.kernel_logits(h_s)
            is_pos = (self.kernel_pol == 1).float().unsqueeze(0)
            pol_p = ip["pol_prob"][:, s]
            pol_prior = pol_p.unsqueeze(1) * is_pos + (1.0 - pol_p.unsqueeze(1)) * (1.0 - is_pos)
            temp = 1.0 if self.training else 0.25
            wk = F.softmax((kl + torch.log(pol_prior.clamp_min(1e-4))) / temp, dim=-1)
            dt_s = 2.0 * torch.tanh(self.phase_head(h_s)).view(B, 1, 1)
            gm_s = self._gain(self.gain_head(h_s).squeeze(-1), ip["regime_probs"][:, s, :])
            ac_s = ip["active_prob"][:, s]

            P_r = torch.einsum("bk,kfw->bfw", wk, self.kernels_r)
            P_i = torch.einsum("bk,kfw->bfw", wk, self.kernels_i)
            ang = -2.0 * math.pi * self.f_idx * dt_s / N_FFT
            P_rot_r = P_r * torch.cos(ang) - P_i * torch.sin(ang)
            P_rot_i = P_r * torch.sin(ang) + P_i * torch.cos(ang)
            p_in = p_tau.unsqueeze(0)
            sr_u = F.conv_transpose1d(p_in, P_rot_r, padding=hw, groups=B).squeeze(0).view(B, self.n_freq_ev, N_FRAME)
            si_u = F.conv_transpose1d(p_in, P_rot_i, padding=hw, groups=B).squeeze(0).view(B, self.n_freq_ev, N_FRAME)

            cv_u = torch.complex(
                torch.cat([torch.zeros(B, F_START, N_FRAME, device=device), sr_u], dim=1),
                zero_edge_imag(torch.cat([torch.zeros(B, F_START, N_FRAME, device=device), si_u], dim=1)),
            )
            pk_u = istft_1d(cv_u, win).abs().amax(dim=1).clamp_min(0.15).view(B, 1, 1)
            scale = (gm_s * ac_s).view(B, 1, 1) / pk_u
            sr_k, si_k = sr_u * scale, si_u * scale
            proto_r = proto_r + sr_k
            proto_i = proto_i + si_k
            k_logits_list.append(kl)
            seg_meta.append({"w_k": wk, "dt": dt_s.squeeze(-1).squeeze(-1), "gamma": gm_s, "act": ac_s, "sr": sr_k, "si": si_k})

        res = self.res_head(feat)
        res_r = 0.5 * torch.tanh(res[:, 0]) * self.bin_std
        res_i = 0.5 * torch.tanh(res[:, 1]) * self.bin_std
        gate_map = ip["g_txt_prob"].view(B, 1, 1) * ip["frame_mask"].view(B, 1, N_FRAME)
        Y_ev_r = (1.0 - gate_map * rho) * S_ev.real + gate_map * (proto_r + res_r)
        Y_ev_i = (1.0 - gate_map * rho) * S_ev.imag + gate_map * (proto_i + res_i)
        Y = torch.complex(
            torch.cat([S[:, :F_START, :].real, Y_ev_r], dim=1),
            zero_edge_imag(torch.cat([S[:, :F_START, :].imag, Y_ev_i], dim=1)),
        )
        return {"x0_tilde": istft_1d(Y, win), "Y": Y, "Y_ev": torch.complex(Y_ev_r, Y_ev_i), "intent_pred": ip, "k_logits": torch.stack(k_logits_list, dim=1), "seg_meta": seg_meta}


@torch.no_grad()
def sample_f1_diff_lock(host, plugin, qf_all, qm_all, t_ca, device, mode="diff_lock_4_1", seed=0):
    torch.manual_seed(seed)
    host.eval(); plugin.eval()
    ddim = host.generator.ddim
    tp_s = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)
    gens = []
    for i in range(0, len(qf_all), 128):
        qf, qm = qf_all[i : i + 128].to(device), qm_all[i : i + 128].to(device)
        B = qf.shape[0]
        tp = tp_s.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(qf, qm)
        x = torch.randn((B, 1, 128), device=device)
        x_bg, E_prev = None, None
        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            ae = host.cond_projector(tokens, t, pad)
            pn, _ = host.generator.predict_noise(x, tp, ae, t)
            x0_hat = ddim.predict_x0(x, pn, t)[:, 0, :]
            if step <= t_ca:
                if x_bg is None: x_bg = x.clone()
                pn_bg, _ = host.generator.predict_noise(x_bg, tp, ae, t)
                x0_bg = ddim.predict_x0(x_bg, pn_bg, t)[:, 0, :]
                x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=True)
                out = plugin(x0_hat, t, qf, qm)
                ip = out["intent_pred"]
                smasks, rp = ip["seg_frame_masks"], ip["regime_probs"]
                is_ext = (rp[:, :, 2] >= 0.35).float() * ip["active_prob"]
                is_sub = ((rp[:, :, 1] >= 0.35) & (rp[:, :, 2] < 0.35)).float() * ip["active_prob"]
                ext_f = torch.einsum("bs,sf->bf", is_ext, smasks).clamp(0.0, 1.0)
                sub_f = torch.einsum("bs,sf->bf", is_sub, smasks).clamp(0.0, 1.0)
                g_b = ip["g_txt_prob"].view(B, 1)
                if mode == "diff_lock_4_1":
                    lock_m = torch.maximum((ext_f >= 0.3).float() * float(step <= 4), (sub_f >= 0.3).float() * float(step <= 1)).unsqueeze(1)
                    M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)
                else:
                    lock_m = ((ext_f >= 0.3).float() * float(step <= 4)).unsqueeze(1)
                    M_spec = (torch.maximum(ext_f, 0.7 * sub_f) * g_b).clamp(0.0, 1.0).unsqueeze(1)
                S_bg = stft_1d(x0_bg, win)
                E_cur = out["Y_ev"]
                E_ev = E_cur if E_prev is None else (lock_m * E_prev + (1.0 - lock_m) * E_cur)
                Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, F_START:, :]
                Y_full = torch.complex(
                    torch.cat([S_bg[:, :F_START, :].real, Y_ev.real], dim=1),
                    zero_edge_imag(torch.cat([S_bg[:, :F_START, :].imag, Y_ev.imag], dim=1)),
                )
                x0_tilde = istft_1d(Y_full, win)
                E_prev = Y_ev
                if step == 0: x = x0_tilde.unsqueeze(1); continue
                ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                om_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                x = ddim.reverse(x, (x - ab_s * x0_tilde.unsqueeze(1)) / om_s, t, noise, is_determin=True)
            else:
                x = ddim.reverse(x, pn, t, noise, is_determin=True)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def plot_f1_fig1(plugin, host, kr, kt, kp, device):
    te_meta = dict(np.load(DATA / "test_id_meta_gt.npz"))
    q_te = torch.load(DATA / "qwen_cache" / "test_id.pt", map_location="cpu", weights_only=False)
    win = make_hann(device)
    batch_n = 128
    qf_b, qm_b = q_te["feats"][:batch_n].to(device), q_te["masks"][:batch_n].to(device)
    torch.manual_seed(0)
    with torch.no_grad():
        tp = torch.arange(128, dtype=torch.float32, device=device).unsqueeze(0).expand(batch_n, -1)
        x_v0 = host.sample_ddim((batch_n, 1, 128), tp, qf_b, qm_b)[:, 0, :]
        out = plugin(x_v0, torch.full((batch_n,), 4, device=device, dtype=torch.long), qf_b, qm_b)

    chosen = {}
    for topo in (1, 2, 3, 4):
        cands = []
        for i in range(batch_n):
            for j in range(te_meta["ev_valid"].shape[1]):
                if te_meta["ev_valid"][i, j] and int(te_meta["ev_topology"][i, j]) == topo and int(te_meta["ev_polarity"][i, j]) == 1:
                    c = int(te_meta["ev_center"][i, j]); seg = min(2, int(c * 3 / 128.0))
                    sm = out["seg_meta"][seg]
                    with torch.no_grad():
                        cv = torch.complex(torch.cat([torch.zeros(1, F_START, N_FRAME, device=device), sm["sr"][i:i+1]], dim=1), zero_edge_imag(torch.cat([torch.zeros(1, F_START, N_FRAME, device=device), sm["si"][i:i+1]], dim=1)))
                        pw = istft_1d(cv, win)[0].cpu().numpy()
                    lo, hi = max(0, c - 20), min(128, c + 21)
                    r_seg, p_seg = te_meta["r_gt"][i, lo:hi], pw[lo:hi]
                    corr = float(np.dot(r_seg, p_seg) / (np.linalg.norm(r_seg) * np.linalg.norm(p_seg) + 1e-6))
                    cands.append((corr, i, seg, c, pw))
        cands.sort(key=lambda z: -z[0]); chosen[topo] = cands[0]

    fig = plt.figure(figsize=(16.0, 8.6), facecolor="white")
    gs = gridspec.GridSpec(3, 4, height_ratios=[0.95, 1.0, 1.50], hspace=0.52, wspace=0.34)
    win_cpu = make_hann(torch.device("cpu"))
    rep_k = [[k for k in range(len(kr)) if int(kt[k]) == t and int(kp[k]) == 1][0] for t in (1, 2, 3, 4)]

    for col, (topo, k) in enumerate(zip((1, 2, 3, 4), rep_k)):
        kc = torch.complex(plugin.kernels_r[k].cpu(), plugin.kernels_i[k].cpu())
        ax_m = fig.add_subplot(gs[0, col])
        ax_m.imshow(kc.abs().numpy(), aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
        ax_m.set_title(f"K{k}: {TOPO_NAMES[topo]} (+)\nSTFT |P_k| (16×9, f≥1)", fontsize=9.6, fontweight="bold")
        ax_m.set_yticks([0, 7, 15]); ax_m.set_yticklabels(["f=1", "f=8", "f=16"], fontsize=8)
        ax_m.set_xticks([0, 4, 8]); ax_m.set_xticklabels(["-4", "0", "+4"], fontsize=8)
        if col == 0: ax_m.set_ylabel("Freq Bin", fontsize=9)

        cv = torch.zeros(1, N_FREQ, N_FRAME, dtype=torch.complex64); cv[0, F_START:, 12:21] = kc
        wav_k = istft_1d(cv, win_cpu)[0].numpy()
        ax_w = fig.add_subplot(gs[1, col])
        ax_w.plot(np.arange(-20, 21), wav_k[44:85], color="#2563eb", lw=2.0)
        ax_w.fill_between(np.arange(-20, 21), 0, wav_k[44:85], color="#93c5fd", alpha=0.35)
        ax_w.axhline(0, color="#94a3b8", lw=0.7, ls="--")
        ax_w.set_ylim(-0.65, 1.15); ax_w.set_title(f"Unit Prototype ISTFT(P_{k})", fontsize=9, color="#334155")
        ax_w.set_xlabel("Relative Offset (steps)", fontsize=8)
        if col == 0: ax_w.set_ylabel("Unit Amp", fontsize=9)
        ax_w.grid(alpha=0.2)

    for col, topo in enumerate((1, 2, 3, 4)):
        corr_v, idx_s, seg_s, c_gt, pw = chosen[topo]
        sm = out["seg_meta"][seg_s]
        w_vec = sm["w_k"][idx_s].detach().cpu().numpy()
        gamma_v, dt_v = float(sm["gamma"][idx_s].detach().cpu()), float(sm["dt"][idx_s].detach().cpu())
        lo, hi = max(0, c_gt - 24), min(128, c_gt + 25)
        ax = fig.add_subplot(gs[2, col])
        ax.plot(np.arange(lo, hi), te_meta["r_gt"][idx_s, lo:hi], color="#0f172a", lw=2.0, label="GT Residual")
        ax.plot(np.arange(lo, hi), pw[lo:hi], color="#dc2626", lw=2.0, alpha=0.92, label="Composed Σw_k P_k")
        ax.axhline(0, color="#94a3b8", lw=0.7, ls="--")
        top_idx = np.argsort(-w_vec)[:4]
        ax.set_title(f"{TOPO_NAMES[topo]} (#{idx_s}, r={corr_v:.2f})\nγ={gamma_v:.2f}, δt={dt_v:+.2f}", fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Time Step", fontsize=8.5)
        if col == 0:
            ax.set_ylabel("Event Residual", fontsize=9)
            ax.legend(fontsize=7.3, loc="upper left", frameon=False)
        ax.grid(alpha=0.22)
        ins = ax.inset_axes([0.56, 0.56, 0.41, 0.38])
        vals = [w_vec[j] for j in top_idx]
        ins.bar(range(4), vals, color=["#dc2626", "#f97316", "#64748b", "#94a3b8"], width=0.68)
        ins.set_xticks(range(4)); ins.set_xticklabels([f"K{j}" for j in top_idx], fontsize=6.5)
        ins.set_yticks([]); ins.set_ylim(0, max(max(vals) * 1.28, 0.2)); ins.set_title("Mix w_k", fontsize=6.8, pad=2)
        ins.set_facecolor("#f8fafc")
        for sp in ("top", "right"): ins.spines[sp].set_visible(False)

    fig.suptitle("Multi-Kernel STFT Composition with f≥1 Unlocked (DC f=0 Frozen + Renorm + l_topo)", fontsize=13.2, fontweight="bold", y=0.985)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT / "fig_kernel_composition_f1.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {FIG_OUT / 'fig_kernel_composition_f1.png'}", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    te_x = np.load(DATA / "test_id_ts.npy")[:, :, 0].astype(np.float32)
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    te_caps = [str(c) for c in np.load(DATA / "test_id_text_caps.npy", allow_pickle=True)]
    te_meta = dict(np.load(DATA / "test_id_meta_gt.npz"))
    q_tr = torch.load(DATA / "qwen_cache" / "train.pt", map_location="cpu", weights_only=False)
    q_te = torch.load(DATA / "qwen_cache" / "test_id.pt", map_location="cpu", weights_only=False)

    kr, ki, kt, kp = build_f1_kernels(tr_meta, K_OUT / "unit_kernels_16x9.npz", device)
    bin_std = compute_bin_std_f1(tr_meta["r_gt"], device)

    ckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    for p in host.parameters(): p.requires_grad_(False)
    host.eval()

    torch.manual_seed(0)
    plugin = LSIHF1KernelFixPlugin(kr, ki, kt, kp, bin_std).to(device)
    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), q_tr["feats"], q_tr["masks"], 20, 1, device)
    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    tr_x_flat = tr_x[:, :, 0]
    for ep in range(1, 21):
        plugin.train()
        tot_l, tp_l = [], []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b.to(device), t_b.to(device), q_tr["feats"][idx_np].to(device), q_tr["masks"][idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            l_topo = compute_kernel_topo_loss(out["k_logits"], plugin.kernel_topo, tr_meta, idx_np, device)
            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            S_gt_ev = stft_1d(x0_gt)[:, F_START:, :]
            Y_ev = out["Y_ev"]
            M_spec = out["intent_pred"]["frame_mask"].detach().unsqueeze(1)
            denom = (M_spec.sum() * N_FREQ_EV).clamp_min(1.0)
            l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int + 0.5 * l_topo
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
            tot_l.append(float(loss.detach())); tp_l.append(float(l_topo.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[f>=1 KernelFix] ep {ep:02d}/20 loss={np.mean(tot_l):.4f} l_topo={np.mean(tp_l):.4f}", flush=True)
    torch.save(plugin.state_dict(), OUT / "lsih_f1_kfix.pt")

    res = {}
    for lbl, mode in [("f1_kfix_diff_lock_4_1", "diff_lock_4_1"), ("f1_kfix_diff_lock_4_0s", "diff_lock_4_0s")]:
        arr = sample_f1_diff_lock(host, plugin, q_te["feats"], q_te["masks"], 20, device, mode=mode, seed=0)
        dist = eval_cttp_and_jftsd(arr, te_caps, device)
        accr = eval_accr(arr, te_meta, device)
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x))))
        res[lbl] = {**dist, **accr, "ACF-MAE": acf_m}
        print(f"  [{lbl:22s}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} FID={dist['FID']:.3f} ACCR={accr['ACCR-All']:.4f} (Seg={accr['ACCR-Seg']:.4f}) Ext={accr['Extreme-Hit']:.4f} Sub={accr['Sub-Compliance']:.4f} Dbl={accr['Double-Peak-Recall']:.4f} FTR={accr['False-Trigger-Rate']:.4f} ACF={acf_m:.4f}", flush=True)

    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot_f1_fig1(plugin, host, kr, kt, kp, device)


if __name__ == "__main__":
    main()
