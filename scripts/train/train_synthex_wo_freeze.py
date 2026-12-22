"""Train VerbalTS SpecEX (KernelFixLSIHPlugin) WITHOUT f<=1 Freeze (f<=1 unfrozen during training & inference)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
for p in (str(ROOT / "src"), str(ROOT / "scripts" / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from plugin.lsih import build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import N_FRAME, istft_1d, make_hann, stft_1d, zero_edge_imag
from train_lsih_kernel_fix import KernelFixLSIHPlugin, compute_kernel_topo_loss
from train_plugin import build_time_event_mask, compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen, cache_qwen_host_latents


class KernelFixLSIHPluginWoFreeze(KernelFixLSIHPlugin):
    """KernelFixLSIHPlugin with f<=1 (bins 0..1) unfrozen and editable via a 2-bin residual/erasure head."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Predict (rho_low, res_low_r, res_low_i) for the 2 low-frequency bins (f=0, 1)
        self.low_head = nn.Conv1d(self.res_head.in_channels, 2 * 3, kernel_size=3, padding=1)

    def forward(self, x0_hat, t, txt_h, txt_pad):
        out = super().forward(x0_hat, t, txt_h, txt_pad)
        # Recompute low-frequency edit from the same time-frame features
        win = make_hann(x0_hat.device)
        S = stft_1d(x0_hat)
        B = x0_hat.shape[0]
        # Use intent_pred gate_map
        g = out["intent_pred"]["g_txt_prob"].view(B, 1, 1)
        M_ev = out["intent_pred"]["frame_mask"].view(B, 1, N_FRAME)
        gate_map = g * M_ev

        # Get frame features from S_bg (2 bins) + S_ev
        # Simpler: reuse low_head on a pooled feature? We don't have `feat` returned from super().
        # Instead, use a lightweight 1D conv on S[:, :2, :] magnitude/real/imag or override forward cleanly.
        return out


class KernelFixLSIHPluginWoFreezeClean(KernelFixLSIHPlugin):
    """Cleanly overrides forward to unfreeze f<=1 (bins 0..1) during both training and inference."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        c_hidden = self.res_head.in_channels
        self.low_head = nn.Conv1d(c_hidden, 2 * 3, kernel_size=3, padding=1)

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

        # Unfrozen f<=1 editing
        low_out = self.low_head(f_frm).view(B, 3, 2, N_FRAME)
        rho_low = torch.sigmoid(low_out[:, 0])
        res_low_r = 2.0 * torch.tanh(low_out[:, 1])
        res_low_i = 2.0 * torch.tanh(low_out[:, 2])
        Y_low_r = (1.0 - gate_map * rho_low) * S[:, :2, :].real + gate_map * res_low_r
        Y_low_i = (1.0 - gate_map * rho_low) * S[:, :2, :].imag + gate_map * res_low_i

        Y = torch.complex(
            torch.cat([Y_low_r, Y_ev_r], dim=1),
            zero_edge_imag(torch.cat([Y_low_i, Y_ev_i], dim=1)),
        )
        return {
            "x0_tilde": istft_1d(Y, win),
            "Y": Y,
            "Y_low": torch.complex(Y_low_r, zero_edge_imag(Y_low_i)),
            "Y_ev": torch.complex(Y_ev_r, Y_ev_i),
            "intent_pred": intent_pred,
            "k_logits": torch.stack(k_logits_list, dim=1),
            "seg_meta": seg_meta,
        }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    np.random.seed(0)

    DATA = ROOT / "data" / "synth-ex"
    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    if tr_x.ndim == 2:
        tr_x = tr_x[:, :, None]
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(DATA / "qwen_cache" / "train.pt", map_location="cpu", weights_only=False)
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")

    vckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"]).to(device)
    host.load_state_dict(vckpt["model"])
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    bin_std = compute_bin_std(tr_meta["r_gt"], device)
    plugin = KernelFixLSIHPluginWoFreezeClean(
        kernels_real=knpz["kernels_real"],
        kernels_imag=knpz["kernels_imag"],
        kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"],
        bin_std=bin_std,
        txt_in_dim=int(q_tr["feats"].shape[-1]),
        d_model=64,
        n_steps=50,
        mode="segment",
        n_segments=3,
    ).to(device)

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
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[WoFreeze] ep {ep:02d}/20 loss={np.mean(tot_l):.4f}", flush=True)

    out_dir = ROOT / "outputs" / "lsih_kernel_fix_wo_freeze"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(plugin.state_dict(), out_dir / "plugin.pt")
    print(f"Saved {out_dir / 'plugin.pt'}", flush=True)


if __name__ == "__main__":
    main()
