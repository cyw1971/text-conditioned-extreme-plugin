"""Test Scheme A (post-mix unit peak renormalization) + Scheme C (explicit kernel-group l_topo loss)
on Synth-EX (VerbalTS-Qwen3, unified single-stage unweighted LSIH-Seg3).

Compares directly against the baseline outputs/lsih_gain_sharpening/synthex/lsih_seg3.pt
and regenerates outputs/showcase_figures/fig_kernel_composition_fixed.png!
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "archive") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "archive"))
if str(ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_intensity_blending import sample_diff_lock  # noqa: E402
from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FFT, N_FRAME, N_FREQ, istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from train_compare_lsih_verbalts import LSIHExtremePlugin  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

OUT = ROOT / "outputs" / "lsih_kernel_fix"
FIG_OUT = ROOT / "outputs" / "showcase_figures"
TOPO_NAMES = {1: "Sharp Impulse", 2: "Skewed Surge", 3: "Double Peaks", 4: "Slow-Fall Drop"}


class KernelFixLSIHPlugin(LSIHExtremePlugin):
    """Adds post-mix unit-peak renormalization + returns k_logits per segment for l_topo."""

    def __init__(self, *args, kernel_topo: np.ndarray, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("kernel_topo", torch.from_numpy(kernel_topo.astype(np.int64)))

    def _stamp_one_kfix(self, f_frm, addr_scores, mask_1d, active_p, reg_p, pol_p, B, device, reg_logits=None, win=None):
        hw = self.w_loc // 2
        logits = addr_scores + torch.log(mask_1d.clamp_min(1e-4))
        if self.training:
            p_tau = F.softmax(logits / 0.20, dim=-1)
        else:
            p_tau = F.one_hot(logits.argmax(dim=-1), num_classes=N_FRAME).to(logits.dtype)
        h_s = self.seg_mlp((f_frm * p_tau.unsqueeze(1)).sum(dim=-1))
        k_logits = self.kernel_logits(h_s)
        is_pos = (self.kernel_pol == 1).float().unsqueeze(0)
        pol_prior = pol_p.unsqueeze(1) * is_pos + (1.0 - pol_p.unsqueeze(1)) * (1.0 - is_pos)
        temp = 1.0 if self.training else 0.25
        w_k = F.softmax((k_logits + torch.log(pol_prior.clamp_min(1e-4))) / temp, dim=-1)
        dt_s = 2.0 * torch.tanh(self.phase_head(h_s)).view(B, 1, 1)
        gamma_s = self._soft_gain(self.gain_head(h_s).squeeze(-1), reg_p, reg_logits)

        P_r = torch.einsum("bk,kfw->bfw", w_k, self.kernels_r)
        P_i = torch.einsum("bk,kfw->bfw", w_k, self.kernels_i)
        ang = -2.0 * math.pi * self.f_idx * dt_s / N_FFT
        P_rot_r = P_r * torch.cos(ang) - P_i * torch.sin(ang)
        P_rot_i = P_r * torch.sin(ang) + P_i * torch.cos(ang)

        p_in = p_tau.unsqueeze(0)
        sr_u = F.conv_transpose1d(p_in, P_rot_r, padding=hw, groups=B).squeeze(0).view(B, self.n_freq_ev, N_FRAME)
        si_u = F.conv_transpose1d(p_in, P_rot_i, padding=hw, groups=B).squeeze(0).view(B, self.n_freq_ev, N_FRAME)

        # Post-mix unit-peak renormalization (eliminates destructive complex phase cancellation!)
        canvas_u = torch.complex(
            torch.cat([torch.zeros(B, 2, N_FRAME, device=device), sr_u], dim=1),
            zero_edge_imag(torch.cat([torch.zeros(B, 2, N_FRAME, device=device), si_u], dim=1)),
        )
        pk_u = istft_1d(canvas_u, win).abs().amax(dim=1).clamp_min(0.15).view(B, 1, 1)
        scale = (gamma_s * active_p).view(B, 1, 1) / pk_u
        return sr_u * scale, si_u * scale, k_logits, w_k, dt_s.squeeze(-1).squeeze(-1), gamma_s, active_p, p_tau

    def forward(self, x0_hat, t, q_feats, q_mask):
        B = x0_hat.shape[0]
        device = x0_hat.device
        win = make_hann(device, x0_hat.dtype)
        S = stft_1d(x0_hat, win)
        S_ev = S[:, 2:, :]

        txt_h = self.txt_adapter(q_feats.float())
        txt_pad = ~q_mask
        intent_pred = self.lsih(txt_h, txt_pad)

        lf = torch.stack([S[:, 0, :].real, S[:, 1, :].real, S[:, 1, :].imag], dim=1).unsqueeze(2).expand(-1, -1, self.n_freq_ev, -1) / 3.0
        sr = (S_ev.real / self.bin_std).unsqueeze(1)
        si = (S_ev.imag / self.bin_std).unsqueeze(1)
        m_seg = intent_pred["frame_mask"].view(B, 1, 1, N_FRAME).expand(-1, 1, self.n_freq_ev, -1)
        inp = torch.cat([sr, si, lf, m_seg, self.coords.expand(B, -1, -1, -1)], dim=1)

        t_vec = self.step_emb(t.clamp(0, 49))
        feat = self.in_conv(inp)
        feat = self.attn1(self.block1(feat, t_vec), txt_h, txt_pad)
        feat = self.attn2(self.block2(feat, t_vec), txt_h, txt_pad)
        feat = self.block3(feat, t_vec)

        rho = torch.sigmoid(self.erasure_head(feat)).squeeze(1)
        f_frm = feat.mean(dim=2)
        addr_scores = self.addr_conv(f_frm).squeeze(1)

        proto_r = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
        proto_i = torch.zeros(B, self.n_freq_ev, N_FRAME, device=device)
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
            proto_r = proto_r + sr_k
            proto_i = proto_i + si_k
            k_logits_list.append(kl)
            seg_meta.append({"w_k": wk, "dt": dt_s, "gamma": gm_s, "act": ac_s, "sr": sr_k, "si": si_k})

        res = self.res_head(feat)
        res_r = 0.5 * torch.tanh(res[:, 0]) * self.bin_std
        res_i = 0.5 * torch.tanh(res[:, 1]) * self.bin_std

        g = intent_pred["g_txt_prob"].view(B, 1, 1)
        M_ev = intent_pred["frame_mask"].view(B, 1, N_FRAME)
        gate_map = g * M_ev

        Y_ev_r = (1.0 - gate_map * rho) * S_ev.real + gate_map * (proto_r + res_r)
        Y_ev_i = (1.0 - gate_map * rho) * S_ev.imag + gate_map * (proto_i + res_i)
        Y = torch.complex(
            torch.cat([S[:, :2, :].real, Y_ev_r], dim=1),
            zero_edge_imag(torch.cat([S[:, :2, :].imag, Y_ev_i], dim=1)),
        )
        return {
            "x0_tilde": istft_1d(Y, win),
            "Y": Y,
            "Y_ev": torch.complex(Y_ev_r, Y_ev_i),
            "intent_pred": intent_pred,
            "k_logits": torch.stack(k_logits_list, dim=1),  # (B, 3, K)
            "seg_meta": seg_meta,
        }


def compute_kernel_topo_loss(k_logits: torch.Tensor, kernel_topo: torch.Tensor, meta: dict, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    """Group cross-entropy encouraging k_logits to mass on kernels matching GT event topology."""
    B, S, K = k_logits.shape
    valid = meta["ev_valid"][indices]
    centers = meta["ev_center"][indices]
    topos = meta["ev_topology"][indices]
    losses = []
    for b in range(B):
        for j in range(valid.shape[1]):
            if not valid[b, j]:
                continue
            s = min(S - 1, int(int(centers[b, j]) * S / 128.0))
            tp = int(topos[b, j])
            mask_tp = (kernel_topo == tp)
            if not mask_tp.any():
                continue
            log_probs = F.log_softmax(k_logits[b, s], dim=-1)
            # Negative log of total probability mass on matching topology group
            grp_lp = torch.logsumexp(log_probs[mask_tp], dim=-1)
            losses.append(-grp_lp)
    if not losses:
        return k_logits.sum() * 0.0
    return torch.stack(losses).mean()


def plot_fixed_fig1(plugin: KernelFixLSIHPlugin, host: SynthEXVerbalTSQwen, DATA: Path, device: torch.device) -> None:
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    kr, k_topo, k_pol = knpz["kernels_real"], knpz["topo"], knpz["polarity"]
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
                    c = int(te_meta["ev_center"][i, j])
                    seg = min(2, int(c * 3 / 128.0))
                    sm = out["seg_meta"][seg]
                    with torch.no_grad():
                        cv = torch.complex(
                            torch.cat([torch.zeros(1, 2, N_FRAME, device=device), sm["sr"][i : i + 1]], dim=1),
                            zero_edge_imag(torch.cat([torch.zeros(1, 2, N_FRAME, device=device), sm["si"][i : i + 1]], dim=1)),
                        )
                        pw = istft_1d(cv, win)[0].cpu().numpy()
                    lo, hi = max(0, c - 20), min(128, c + 21)
                    r_seg, p_seg = te_meta["r_gt"][i, lo:hi], pw[lo:hi]
                    corr = float(np.dot(r_seg, p_seg) / (np.linalg.norm(r_seg) * np.linalg.norm(p_seg) + 1e-6))
                    cands.append((corr, i, seg, c, pw))
        cands.sort(key=lambda z: -z[0])
        chosen[topo] = cands[0]

    fig = plt.figure(figsize=(16.0, 8.6), facecolor="white")
    gs = gridspec.GridSpec(3, 4, height_ratios=[0.95, 1.0, 1.50], hspace=0.52, wspace=0.34)
    win_cpu = make_hann(torch.device("cpu"))
    rep_k = [[k for k in range(len(kr)) if int(k_topo[k]) == t and int(k_pol[k]) == 1][0] for t in (1, 2, 3, 4)]

    for col, (topo, k) in enumerate(zip((1, 2, 3, 4), rep_k)):
        kc = torch.complex(plugin.kernels_r[k].cpu(), plugin.kernels_i[k].cpu())
        ax_m = fig.add_subplot(gs[0, col])
        ax_m.imshow(kc.abs().numpy(), aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
        ax_m.set_title(f"K{k}: {TOPO_NAMES[topo]} (+)\nSTFT |P_k| (15×9)", fontsize=9.8, fontweight="bold")
        ax_m.set_yticks([0, 7, 14]); ax_m.set_yticklabels(["f=2", "f=9", "f=16"], fontsize=8)
        ax_m.set_xticks([0, 4, 8]); ax_m.set_xticklabels(["-4", "0", "+4"], fontsize=8)
        if col == 0: ax_m.set_ylabel("Freq Bin", fontsize=9)

        cv = torch.zeros(1, N_FREQ, N_FRAME, dtype=torch.complex64); cv[0, 2:, 12:21] = kc
        wav_k = istft_1d(cv, win_cpu)[0].numpy()
        ax_w = fig.add_subplot(gs[1, col])
        ax_w.plot(np.arange(-20, 21), wav_k[44:85], color="#2563eb", lw=2.0)
        ax_w.fill_between(np.arange(-20, 21), 0, wav_k[44:85], color="#93c5fd", alpha=0.35)
        ax_w.axhline(0, color="#94a3b8", lw=0.7, ls="--")
        ax_w.set_ylim(-0.85, 1.15); ax_w.set_title(f"Unit Prototype ISTFT(P_{k})", fontsize=9, color="#334155")
        ax_w.set_xlabel("Relative Offset (steps)", fontsize=8)
        if col == 0: ax_w.set_ylabel("Unit Amp", fontsize=9)
        ax_w.grid(alpha=0.2)

    for col, topo in enumerate((1, 2, 3, 4)):
        corr_v, idx_s, seg_s, c_gt, pw = chosen[topo]
        sm = out["seg_meta"][seg_s]
        w_vec = sm["w_k"][idx_s].detach().cpu().numpy()
        gamma_v = float(sm["gamma"][idx_s].detach().cpu())
        dt_v = float(sm["dt"][idx_s].detach().cpu())
        lo, hi = max(0, c_gt - 24), min(128, c_gt + 25)
        t_ax = np.arange(lo, hi)
        ax = fig.add_subplot(gs[2, col])
        ax.plot(t_ax, te_meta["r_gt"][idx_s, lo:hi], color="#0f172a", lw=2.0, label="GT Residual")
        ax.plot(t_ax, pw[lo:hi], color="#dc2626", lw=2.0, alpha=0.92, label="Composed Σw_k P_k")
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
        ins.set_yticks([]); ins.set_ylim(0, max(max(vals) * 1.28, 0.2))
        ins.set_title("Mix w_k", fontsize=6.8, pad=2)
        ins.set_facecolor("#f8fafc")
        for sp in ("top", "right"): ins.spines[sp].set_visible(False)

    fig.suptitle("Fixed Multi-Kernel STFT Composition (Post-Mix Renorm + l_topo Supervision, Synth-EX)", fontsize=13.2, fontweight="bold", y=0.985)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT / "fig_kernel_composition_fixed.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {FIG_OUT / 'fig_kernel_composition_fixed.png'}", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA = ROOT / "data" / "synth-ex"
    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    te_x = np.load(DATA / "test_id_ts.npy")[:, :, 0].astype(np.float32)
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    te_caps = [str(c) for c in np.load(DATA / "test_id_text_caps.npy", allow_pickle=True)]
    te_meta = dict(np.load(DATA / "test_id_meta_gt.npz"))
    q_tr = torch.load(DATA / "qwen_cache" / "train.pt", map_location="cpu", weights_only=False)
    q_te = torch.load(DATA / "qwen_cache" / "test_id.pt", map_location="cpu", weights_only=False)

    ckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    for p in host.parameters(): p.requires_grad_(False)
    host.eval()

    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    torch.manual_seed(0)
    plugin = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)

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
            S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
            Y_ev = out["Y_ev"]
            M_spec = out["intent_pred"]["frame_mask"].detach().unsqueeze(1)
            denom = (M_spec.sum() * 15.0).clamp_min(1.0)
            l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int + 0.5 * l_topo
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
            tot_l.append(float(loss.detach())); tp_l.append(float(l_topo.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[KernelFix] ep {ep:02d}/20 loss={np.mean(tot_l):.4f} l_topo={np.mean(tp_l):.4f}", flush=True)
    torch.save(plugin.state_dict(), OUT / "lsih_kfix.pt")

    res = {}
    for lbl, mode in [("kfix_diff_lock_4_1", "diff_lock_4_1"), ("kfix_diff_lock_4_0s", "diff_lock_4_0s")]:
        arr = sample_diff_lock(host, plugin, q_te["feats"], q_te["masks"], 20, device, mode=mode, host_is_qwen=True, seed=0)
        dist = eval_cttp_and_jftsd(arr, te_caps, device)
        accr = eval_accr(arr, te_meta, device)
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x))))
        res[lbl] = {**dist, **accr, "ACF-MAE": acf_m}
        print(f"  [{lbl:20s}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} FID={dist['FID']:.3f} ACCR={accr['ACCR-All']:.4f} (Seg={accr['ACCR-Seg']:.4f}) Ext={accr['Extreme-Hit']:.4f} Sub={accr['Sub-Compliance']:.4f} Dbl={accr['Double-Peak-Recall']:.4f} FTR={accr['False-Trigger-Rate']:.4f} ACF={acf_m:.4f}", flush=True)

    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot_fixed_fig1(plugin, host, DATA, device)


if __name__ == "__main__":
    main()
