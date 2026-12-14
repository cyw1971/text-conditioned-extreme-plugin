"""Train & compare 3 zero-regex LSIH variants on frozen VerbalTS-Qwen3 (Synth-EX):
  1) LSIH-Seg3  (mode='segment', n_segments=3)
  2) LSIH-Seg4  (mode='segment', n_segments=4)
  3) LSIH-Frame (mode='frame', continuous 33-frame soft gating)

Evaluates on BOTH:
  - test_id (standard captions)
  - test_id_paraphrase (all regex keywords replaced with unseen synonyms)
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict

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

from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from plugin.affine_learner import TFConvBlock, FullResCrossAttn2D  # noqa: E402
from plugin.lsih import LearnableSemanticIntentHead, build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FFT, N_FRAME, N_FREQ, istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from synthex.generator import THETA_EXT, THETA_VIS  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
HOST_CKPT = ROOT / "outputs" / "verbalts_qwen_host" / "best.pt"
KERNEL_NPZ = ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz"
OUT = ROOT / "outputs" / "lsih_comparison_verbalts"

_PARAPHRASE_MAP = [
    (r"\bat the beginning\b", "in the opening portion"),
    (r"\bin the early stage\b", "during the first stretch"),
    (r"\bnear the start\b", "shortly after onset"),
    (r"\bduring the initial phase\b", "over the earliest interval"),
    (r"\bin the middle\b", "around the halfway point"),
    (r"\baround the mid-section\b", "near the central stretch"),
    (r"\bduring the central part\b", "across the midsection"),
    (r"\bmidway through\b", "halfway along"),
    (r"\bat the end\b", "near the closing interval"),
    (r"\btowards the end\b", "approaching the finish"),
    (r"\bin the final stage\b", "during the concluding span"),
    (r"\bnear the tail\b", "close to the ending"),
    (r"\bextreme\b", "dramatic"),
    (r"\bsevere\b", "intense"),
    (r"\babruptly large\b", "suddenly huge"),
    (r"\bthreshold-exceeding\b", "oversized"),
    (r"\bmild\b", "gentle"),
    (r"\bmoderate\b", "tempered"),
    (r"\bnormal-range\b", "ordinary"),
    (r"\bvisible yet sub-threshold\b", "noticeable yet contained"),
    (r"\bno local spikes\b", "free of sudden impulses"),
    (r"\bremains smooth\b", "stays calm and even"),
    (r"\bno localized peaks\b", "no isolated excursions"),
]


def paraphrase_caps(caps: list[str]) -> list[str]:
    out = []
    for c in caps:
        s = str(c)
        for pat, rep in _PARAPHRASE_MAP:
            s = re.sub(pat, rep, s, flags=re.IGNORECASE)
        out.append(s)
    return out


def ensure_paraphrase_qwen_cache(caps_para: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cache_pt = QWEN_CACHE / "test_id_paraphrase.pt"
    if cache_pt.is_file():
        d = torch.load(cache_pt, map_location="cpu", weights_only=False)
        return d["feats"], d["masks"]
    from transformers import AutoModel, AutoTokenizer
    model_id = os.environ.get("QWEN_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    print(f"Caching paraphrased test_id with {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
    max_len = 40
    feats = torch.zeros((len(caps_para), max_len, mdl.config.hidden_size), dtype=torch.float16)
    masks = torch.zeros((len(caps_para), max_len), dtype=torch.bool)
    with torch.no_grad():
        for i in range(0, len(caps_para), 128):
            batch = caps_para[i : i + 128]
            enc = tok(batch, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt").to(device)
            out = mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            feats[i : i + len(batch)] = out.last_hidden_state.to(dtype=torch.float16).cpu()
            masks[i : i + len(batch)] = enc["attention_mask"].bool().cpu()
    torch.save({"feats": feats, "masks": masks}, cache_pt)
    del mdl
    torch.cuda.empty_cache()
    return feats, masks


class LSIHExtremePlugin(nn.Module):
    """Zero-regex STFT Extreme Plugin powered by LearnableSemanticIntentHead (segment or frame)."""

    def __init__(
        self,
        kernels_real: np.ndarray,
        kernels_imag: np.ndarray,
        kernel_pol: np.ndarray,
        bin_std: np.ndarray,
        txt_in_dim: int = 1024,
        d_model: int = 64,
        n_steps: int = 50,
        mode: str = "segment",
        n_segments: int = 3,
        gain_mode: str = "soft",
        gain_temp: float = 0.25,
        tau_ext: float = 0.30,
        tau_sub: float = 0.35,
        use_host_cue: bool = False,
    ):
        super().__init__()
        self.mode = mode
        self.n_segments = n_segments
        self.gain_mode = gain_mode
        self.gain_temp = float(gain_temp)
        self.tau_ext = float(tau_ext)
        self.tau_sub = float(tau_sub)
        self.use_host_cue = bool(use_host_cue)
        self.d_model = d_model
        self.n_freq_ev = N_FREQ - 2
        self.n_kernels = kernels_real.shape[0]
        self.w_loc = kernels_real.shape[-1]

        k_complex = torch.complex(
            torch.from_numpy(kernels_real.astype(np.float32)),
            torch.from_numpy(kernels_imag.astype(np.float32)),
        )
        win = make_hann(torch.device("cpu"))
        hw = self.w_loc // 2
        for k in range(self.n_kernels):
            canvas = torch.zeros(1, N_FREQ, N_FRAME, dtype=torch.complex64)
            canvas[0, 2:, 16 - hw : 16 + hw + 1] = k_complex[k]
            pk = float(istft_1d(canvas, win).abs().max().clamp_min(1e-6))
            k_complex[k] = k_complex[k] / pk
        self.register_buffer("kernels_r", k_complex.real)
        self.register_buffer("kernels_i", k_complex.imag)
        self.register_buffer("kernel_pol", torch.from_numpy(kernel_pol.astype(np.int64)))
        self.register_buffer("bin_std", torch.from_numpy(bin_std.astype(np.float32)).view(1, self.n_freq_ev, 1))
        self.register_buffer("f_idx", torch.arange(2, N_FREQ, dtype=torch.float32).view(1, self.n_freq_ev, 1))

        f_coord = torch.linspace(-1.0, 1.0, self.n_freq_ev).view(1, 1, self.n_freq_ev, 1).expand(1, 1, self.n_freq_ev, N_FRAME)
        t_coord = torch.linspace(-1.0, 1.0, N_FRAME).view(1, 1, 1, N_FRAME).expand(1, 1, self.n_freq_ev, N_FRAME)
        self.register_buffer("coords", torch.cat([f_coord, t_coord], dim=1))

        self.txt_adapter = nn.Sequential(
            nn.Linear(txt_in_dim, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, d_model),
        )
        self.lsih = LearnableSemanticIntentHead(
            d_model=d_model, mode=mode, n_segments=n_segments, n_frames=N_FRAME,
            use_host_cue=self.use_host_cue,
        )

        self.step_emb = nn.Sequential(nn.Embedding(n_steps, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.in_conv = nn.Conv2d(8, d_model, kernel_size=3, padding=1)
        self.block1 = TFConvBlock(d_model, d_model)
        self.attn1 = FullResCrossAttn2D(d_model, d_model, n_heads=4)
        self.block2 = TFConvBlock(d_model, d_model)
        self.attn2 = FullResCrossAttn2D(d_model, d_model, n_heads=4)
        self.block3 = TFConvBlock(d_model, d_model)

        self.erasure_head = nn.Conv2d(d_model, 1, kernel_size=1)
        nn.init.zeros_(self.erasure_head.weight)
        nn.init.constant_(self.erasure_head.bias, -2.5)

        self.addr_conv = nn.Conv1d(d_model, 1, kernel_size=3, padding=1)
        self.seg_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.kernel_logits = nn.Linear(d_model, self.n_kernels)
        self.phase_head = nn.Linear(d_model, 1)
        self.gain_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.phase_head.weight)
        nn.init.zeros_(self.phase_head.bias)

        self.res_head = nn.Conv2d(d_model, 2, kernel_size=1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def _soft_gain(self, z: torch.Tensor, reg_probs: torch.Tensor, reg_logits: torch.Tensor | None = None) -> torch.Tensor:
        g_sub = THETA_VIS + (THETA_EXT - 0.10 - THETA_VIS) * torch.sigmoid(z)
        g_ext = THETA_EXT + 0.15 + F.softplus(z)
        if self.training or self.gain_mode == "soft":
            return reg_probs[:, 1] * g_sub + reg_probs[:, 2] * g_ext
        if self.gain_mode == "temp":
            if reg_logits is not None:
                p = F.softmax(reg_logits / self.gain_temp, dim=-1)
            else:
                p = F.softmax(torch.log(reg_probs.clamp_min(1e-6)) / self.gain_temp, dim=-1)
            return p[:, 1] * g_sub + p[:, 2] * g_ext
        if self.gain_mode == "thresh":
            p_sub = reg_probs[:, 1]
            p_ext = reg_probs[:, 2]
            soft_val = p_sub * g_sub + p_ext * g_ext
            out = torch.where(p_sub >= self.tau_sub, g_sub, soft_val)
            out = torch.where(p_ext >= self.tau_ext, g_ext, out)
            return out
        if self.gain_mode == "argmax":
            cls = reg_probs.argmax(dim=-1)
            out = torch.zeros_like(g_sub)
            out = torch.where(cls == 1, g_sub, out)
            out = torch.where(cls == 2, g_ext, out)
            return out
        raise ValueError(f"Unsupported gain_mode: {self.gain_mode}")

    def _stamp_one(self, f_frm, addr_scores, mask_1d, active_p, reg_p, pol_p, B, device, reg_logits=None):
        hw = self.w_loc // 2
        logits = addr_scores + torch.log(mask_1d.clamp_min(1e-4))
        if self.training:
            p_tau = F.softmax(logits / 0.20, dim=-1)
        else:
            p_tau = F.one_hot(logits.argmax(dim=-1), num_classes=N_FRAME).to(logits.dtype)
        h_s = self.seg_mlp((f_frm * p_tau.unsqueeze(1)).sum(dim=-1))
        k_logits = self.kernel_logits(h_s)
        # Soft polarity prior
        is_pos = (self.kernel_pol == 1).float().unsqueeze(0)
        pol_prior = pol_p.unsqueeze(1) * is_pos + (1.0 - pol_p.unsqueeze(1)) * (1.0 - is_pos)
        w_k = F.softmax(k_logits + torch.log(pol_prior.clamp_min(1e-4)), dim=-1)
        dt_s = 2.0 * torch.tanh(self.phase_head(h_s)).view(B, 1, 1)
        gamma_s = self._soft_gain(self.gain_head(h_s).squeeze(-1), reg_p, reg_logits)

        P_r = torch.einsum("bk,kfw->bfw", w_k, self.kernels_r)
        P_i = torch.einsum("bk,kfw->bfw", w_k, self.kernels_i)
        ang = -2.0 * math.pi * self.f_idx * dt_s / N_FFT
        P_rot_r = (P_r * torch.cos(ang) - P_i * torch.sin(ang)) * (gamma_s * active_p).view(B, 1, 1)
        P_rot_i = (P_r * torch.sin(ang) + P_i * torch.cos(ang)) * (gamma_s * active_p).view(B, 1, 1)

        p_in = p_tau.unsqueeze(0)
        sr = F.conv_transpose1d(p_in, P_rot_r, padding=hw, groups=B).squeeze(0).view(B, self.n_freq_ev, N_FRAME)
        si = F.conv_transpose1d(p_in, P_rot_i, padding=hw, groups=B).squeeze(0).view(B, self.n_freq_ev, N_FRAME)
        return sr, si

    def forward(self, x0_hat: torch.Tensor, t: torch.Tensor, q_feats: torch.Tensor, q_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = x0_hat.shape[0]
        device = x0_hat.device
        win = make_hann(device, x0_hat.dtype)
        S = stft_1d(x0_hat, win)
        S_ev = S[:, 2:, :]

        txt_h = self.txt_adapter(q_feats.float())
        txt_pad = ~q_mask
        host_ctx = None
        if self.use_host_cue:
            ev_e = (S_ev.abs() / self.bin_std).mean(dim=1)  # (B, 33)
            lf_mag = S[:, 1, :].abs()
            lf_diff = F.pad((lf_mag[:, 1:] - lf_mag[:, :-1]).abs(), (1, 0))
            host_ctx = torch.stack([ev_e, lf_mag, lf_diff], dim=1)
        intent_pred = self.lsih(txt_h, txt_pad, host_ctx=host_ctx)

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
        if self.mode in ("segment", "gaussian"):
            smasks = intent_pred["seg_frame_masks"]
            for s in range(self.n_segments):
                sm_b = smasks[s].unsqueeze(0).expand(B, -1) if smasks.ndim == 2 else smasks[:, s, :]
                st_r, st_i = self._stamp_one(
                    f_frm, addr_scores, sm_b,
                    intent_pred["active_prob"][:, s],
                    intent_pred["regime_probs"][:, s, :],
                    intent_pred["pol_prob"][:, s],
                    B, device,
                    reg_logits=intent_pred["regime_logits"][:, s, :],
                )
                proto_r = proto_r + st_r
                proto_i = proto_i + st_i
        else:
            # Frame-continuous: pool regime & polarity weighted by frame_mask, stamp at peak frame(s)
            fm = intent_pred["frame_mask"]  # (B, 33)
            w_fm = fm / fm.sum(dim=-1, keepdim=True).clamp_min(1e-4)
            reg_p = torch.einsum("bf,bfc->bc", w_fm, intent_pred["regime_probs"])
            pol_p = (w_fm * intent_pred["pol_prob"]).sum(dim=-1)
            act_p = fm.amax(dim=-1)
            st_r, st_i = self._stamp_one(f_frm, addr_scores, fm, act_p, reg_p, pol_p, B, device)
            proto_r = proto_r + st_r
            proto_i = proto_i + st_i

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
        }


@torch.no_grad()
def sample_lsih(host, plugin: LSIHExtremePlugin, qf_all, qm_all, t_ca: int, device, seed: int = 0) -> np.ndarray:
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
        x_bg = None
        x0_prev = None
        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(x, pred_noise, t)[:, 0, :]
            if step <= t_ca:
                if x_bg is None:
                    x_bg = x.clone()
                pn_bg, _ = host.generator.predict_noise(x_bg, tp, attr_emb, t)
                x0_bg = ddim.predict_x0(x_bg, pn_bg, t)[:, 0, :]
                x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=True)
                out = plugin(x0_hat, t, qf, qm)
                ip = out["intent_pred"]
                m_time = (ip["frame_mask"].repeat_interleave(4, dim=1)[:, :128] * ip["g_txt_prob"].view(B, 1)).clamp(0.0, 1.0)
                x0_plugin = out["x0_tilde"]
                if x0_prev is not None:
                    lam_t = (ddim.one_minus_alpha_bar_sqrt[t] ** 2).view(B, 1)
                    x0_ev = lam_t * x0_plugin + (1.0 - lam_t) * x0_prev
                else:
                    x0_ev = x0_plugin
                x0_tilde = m_time * x0_ev + (1.0 - m_time) * x0_bg
                x0_prev = x0_tilde
                if step == 0:
                    x = x0_tilde.unsqueeze(1)
                    continue
                ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                x = ddim.reverse(x, eff_noise, t, noise, is_determin=True)
            else:
                x = ddim.reverse(x, pred_noise, t, noise, is_determin=True)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def run_variant(name: str, mode: str, n_segments: int, host, x0_hats, t_cache, idx_cache, tr_x_flat, tr_meta, q_tr, knpz, bin_std, te_std, te_para, device):
    torch.manual_seed(0)
    t_ca, epochs = 20, 20
    plugin = LSIHExtremePlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode=mode, n_segments=n_segments,
    ).to(device)
    n_p = sum(p.numel() for p in plugin.parameters() if p.requires_grad)
    print(f"\n=== [{name}] params={n_p:,} (LSIH={sum(p.numel() for p in plugin.lsih.parameters()):,}) ===", flush=True)

    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)

    for ep in range(1, epochs + 1):
        plugin.train()
        tot_l, int_l = [], []
        for xh_b, t_b, idx_b in loader:
            xh_b, t_b = xh_b.to(device), t_b.to(device)
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x_flat[idx_np]).to(device)
            qf_b = q_tr["feats"][idx_np].to(device)
            qm_b = q_tr["masks"][idx_np].to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)

            out = plugin(xh_b, t_b, qf_b, qm_b)
            x0_tilde, Y = out["x0_tilde"], out["Y"]
            tgt = build_lsih_targets(tr_meta, idx_np, mode, n_segments, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)

            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            b_gt_t = torch.from_numpy(tr_meta["b_gt"][idx_np]).to(device)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * (((x0_tilde - b_gt_t).abs() * m_time).amax(dim=1) - ((x0_gt - b_gt_t).abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)

            S_gt_ev = stft_1d(x0_gt)[:, 2:, :]
            Y_ev = out["Y_ev"]
            M_spec = out["intent_pred"]["frame_mask"].unsqueeze(1)
            denom = (M_spec.sum() * 15.0).clamp_min(1.0)
            l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)

            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
            int_l.append(float(l_int.detach()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"[{name}] ep {ep:02d}/{epochs} loss={np.mean(tot_l):.4f} l_intent={np.mean(int_l):.4f}", flush=True)

    # Evaluate on standard test_id AND zero-regex paraphrased test_id
    res = {}
    for sp_lbl, (caps, qf, qm, meta) in [("test_id", te_std), ("test_id_paraphrase", te_para)]:
        gen = sample_lsih(host, plugin, qf, qm, t_ca, device, seed=0)
        dist = eval_cttp_and_jftsd(gen, caps, device)
        accr = eval_accr(gen, meta, device)
        res[sp_lbl] = {**dist, **accr}
        print(f"[{name}][{sp_lbl}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f} FTR={accr['False-Trigger-Rate']:.4f}", flush=True)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(HOST_CKPT, map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    tr_x_1c = np.transpose(tr_x, (0, 2, 1))
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    q_tr = torch.load(QWEN_CACHE / "train.pt", map_location="cpu", weights_only=False)
    knpz = np.load(KERNEL_NPZ)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    # Test sets: standard + zero-regex paraphrase
    te_caps = [str(c) for c in np.load(DATA / "test_id_text_caps.npy", allow_pickle=True)]
    te_meta = dict(np.load(DATA / "test_id_meta_gt.npz"))
    q_te = torch.load(QWEN_CACHE / "test_id.pt", map_location="cpu", weights_only=False)
    te_caps_para = paraphrase_caps(te_caps)
    qf_para, qm_para = ensure_paraphrase_qwen_cache(te_caps_para, device)

    # Cache host latents once for all 3 variants (fair comparison!)
    print("Caching frozen VerbalTS-Qwen3 latents over t in [0, 20] (1x, all samples including normal)...", flush=True)
    x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, tr_x_1c, q_tr["feats"], q_tr["masks"], 20, 1, device)

    te_std = (te_caps, q_te["feats"], q_te["masks"], te_meta)
    te_para = (te_caps_para, qf_para, qm_para, te_meta)

    results = {}
    for name, mode, n_seg in [("LSIH-Seg3", "segment", 3), ("LSIH-Seg4", "segment", 4), ("LSIH-Frame", "frame", 1)]:
        results[name] = run_variant(name, mode, n_seg, host, x0_hats, t_cache, idx_cache, tr_x[:, :, 0], tr_meta, q_tr, knpz, bin_std, te_std, te_para, device)

    (OUT / "lsih_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
