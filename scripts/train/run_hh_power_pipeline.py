"""End-to-end pipeline on data/traffic-18k (18,000 train / 1,500 val / 1,000 test):
  1) Precompute Qwen3-Embedding-0.6B token caches (train / val / test)
  2) Train frozen VerbalTS-Qwen3 host (is_determin=False, matching Synth-EX!)
  3) Build k-Shape -> STFT complex prototype kernels (15x9)
  4) Train KernelFixLSIHPlugin (single-stage unweighted LSIH-Seg3 + l_topo)
  5) Tune (tau_ext, diff_lock, temp_k) strictly on val (1,500)
  6) Evaluate V0 + single winning val config once on test (1,000, seed=0)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import istft as scipy_istft
from scipy.signal import stft as scipy_stft
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts" / "archive") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "archive"))
if str(ROOT / "scripts" / "kernels") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "kernels"))
if str(ROOT / "scripts" / "train") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "train"))
if str(ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_spectral_kernels import HALF_T, HALF_W, HOP, N_FFT, PATCH_LEN, W_LOC, compute_istft, compute_stft, kshape_numpy  # noqa: E402
from eval_tcep_bench import acf_vec  # noqa: E402
from eval_transport_cttp_accr import TransportAttrEvaluator, extract_transport_targets, frechet_distance, stats  # noqa: E402
from plugin.lsih import build_lsih_targets, lsih_intent_loss  # noqa: E402
from plugin.stft_utils import N_FRAME, istft_1d, make_hann, stft_1d, zero_edge_imag  # noqa: E402
from run_pure_nonmorph_precip import encode_qwen  # noqa: E402
from run_transport_lsih_unified import add_transport_regime  # noqa: E402
from synthex.eval_models import SynthEXCTTP, tokenize_text  # noqa: E402
from train_lsih_kernel_fix import KernelFixLSIHPlugin, compute_kernel_topo_loss  # noqa: E402
from train_plugin import build_time_event_mask, compute_bin_std  # noqa: E402
from train_plugin_qwen_host import cache_qwen_host_latents  # noqa: E402
from train_real_kfix_v1 import compute_window_extrinsic  # noqa: E402
from train_verbalts_host import build_configs  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "hh-power-16k"
CACHE = DATA / "qwen_cache"
HOST_DIR = ROOT / "outputs" / "hh_power_verbalts_host"
KERN_DIR = ROOT / "outputs" / "hh_power_kernels"
OUT = ROOT / "outputs" / "hh_power_kfix"


def build_traffic_kernels(tr_meta: dict) -> Path:
    KERN_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = KERN_DIR / "unit_kernels_15x9.npz"
    if out_npz.is_file():
        print("Loaded cached HH-POWER-16k kernels:", out_npz, flush=True)
        return out_npz
    r_gt = tr_meta["r_gt"]
    valid, centers, topos, pols = tr_meta["ev_valid"], tr_meta["ev_center"], tr_meta["ev_topology"], tr_meta["ev_polarity"]
    kr_list, ki_list, kt_list, kp_list = [], [], [], []
    for topo in (1, 2, 3, 4):
        patches = []
        for i in range(len(r_gt)):
            for j in range(valid.shape[1]):
                if valid[i, j] and int(topos[i, j]) == topo:
                    c = int(centers[i, j])
                    if HALF_T <= c < 128 - HALF_T:
                        p = r_gt[i, c - HALF_T : c + HALF_T + 1].astype(np.float32)
                        mx = float(np.max(np.abs(p)))
                        if mx > 1e-4:
                            patches.append(p / mx)
        X = np.stack(patches, axis=0)
        cents = kshape_numpy(X, k=2, n_iter=20, seed=0)
        for cent in cents:
            padded = np.zeros(128, dtype=np.float32)
            padded[64 - HALF_T : 64 + HALF_T + 1] = cent
            Z = compute_stft(padded)
            cf = 64 // HOP
            patch_z = Z[2:, cf - HALF_W : cf + HALF_W + 1].copy()
            full_z = np.zeros_like(Z)
            full_z[2:, cf - HALF_W : cf + HALF_W + 1] = patch_z
            rec = compute_istft(full_z)
            pk = float(np.max(np.abs(rec))) + 1e-8
            patch_z = patch_z / pk
            kr_list.append(patch_z.real.astype(np.float32))
            ki_list.append(patch_z.imag.astype(np.float32))
            kt_list.append(topo)
            kp_list.append(1)
    np.savez(
        out_npz,
        kernels_real=np.stack(kr_list),
        kernels_imag=np.stack(ki_list),
        topo=np.array(kt_list, dtype=np.int64),
        polarity=np.array(kp_list, dtype=np.int64),
    )
    print(f"Built {len(kt_list)} k-Shape->STFT kernels -> {out_npz}", flush=True)
    return out_npz


@torch.no_grad()
def sample_qwen_kfix(
    host: SynthEXVerbalTSQwen,
    plugin: KernelFixLSIHPlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    device: torch.device,
    tau_ext: float = 0.35,
    t_ext: int = 4,
    t_sub: int = 1,
    sub_scale: float = 1.0,
    temp_k: float = 0.25,
    t_ca: int = 20,
    seed: int = 0,
) -> np.ndarray:
    import math
    torch.manual_seed(seed)
    host.eval(); plugin.eval()
    plugin.gain_mode = "thresh"; plugin.tau_ext = tau_ext; plugin.tau_sub = tau_ext
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    win = make_hann(device)
    orig_stamp = plugin._stamp_one_kfix

    def _stamp_temp(f_frm, addr_scores, mask_1d, active_p, reg_p, pol_p, B, dev, reg_logits=None, win=None):
        hw = plugin.w_loc // 2
        logits = addr_scores + torch.log(mask_1d.clamp_min(1e-4))
        p_tau = F.one_hot(logits.argmax(dim=-1), num_classes=N_FRAME).to(logits.dtype)
        h_s = plugin.seg_mlp((f_frm * p_tau.unsqueeze(1)).sum(dim=-1))
        k_logits = plugin.kernel_logits(h_s)
        is_pos = (plugin.kernel_pol == 1).float().unsqueeze(0)
        pol_prior = pol_p.unsqueeze(1) * is_pos + (1.0 - pol_p.unsqueeze(1)) * (1.0 - is_pos)
        w_k = F.softmax((k_logits + torch.log(pol_prior.clamp_min(1e-4))) / temp_k, dim=-1)
        dt_s = 2.0 * torch.tanh(plugin.phase_head(h_s)).view(B, 1, 1)
        gamma_s = plugin._soft_gain(plugin.gain_head(h_s).squeeze(-1), reg_p, reg_logits)
        P_r = torch.einsum("bk,kfw->bfw", w_k, plugin.kernels_r)
        P_i = torch.einsum("bk,kfw->bfw", w_k, plugin.kernels_i)
        ang = -2.0 * math.pi * plugin.f_idx * dt_s / 32.0
        P_rot_r = P_r * torch.cos(ang) - P_i * torch.sin(ang)
        P_rot_i = P_r * torch.sin(ang) + P_i * torch.cos(ang)
        p_in = p_tau.unsqueeze(0)
        sr_u = F.conv_transpose1d(p_in, P_rot_r, padding=hw, groups=B).squeeze(0).view(B, plugin.n_freq_ev, N_FRAME)
        si_u = F.conv_transpose1d(p_in, P_rot_i, padding=hw, groups=B).squeeze(0).view(B, plugin.n_freq_ev, N_FRAME)
        canvas_u = torch.complex(
            torch.cat([torch.zeros(B, 2, N_FRAME, device=dev), sr_u], dim=1),
            zero_edge_imag(torch.cat([torch.zeros(B, 2, N_FRAME, device=dev), si_u], dim=1)),
        )
        pk_u = istft_1d(canvas_u, win).abs().amax(dim=1).clamp_min(0.15).view(B, 1, 1)
        scale = (gamma_s * active_p).view(B, 1, 1) / pk_u
        return sr_u * scale, si_u * scale, k_logits, w_k, dt_s.squeeze(-1).squeeze(-1), gamma_s, active_p, p_tau

    plugin._stamp_one_kfix = _stamp_temp
    gens = []
    try:
        for i in range(0, len(qf_all), 128):
            qf = qf_all[i : i + 128].to(device); qm = qm_all[i : i + 128].to(device)
            B = qf.shape[0]; tp = tp_single.unsqueeze(0).expand(B, -1)
            tokens, pad = host.attr_en(qf, qm)
            x = torch.randn((B, 1, 128), device=device)
            x_bg = None; E_prev = None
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
                    x_bg = ddim.reverse(x_bg, pn_bg, t, noise, is_determin=False)
                    out = plugin(x0_hat, t, qf, qm)
                    ip = out["intent_pred"]; smasks = ip["seg_frame_masks"]; rp = ip["regime_probs"]
                    is_ext_seg = (rp[:, :, 2] >= tau_ext).float() * ip["active_prob"]
                    is_sub_seg = ((rp[:, :, 1] >= tau_ext) & (rp[:, :, 2] < tau_ext)).float() * ip["active_prob"]
                    ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                    sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                    g_b = ip["g_txt_prob"].view(B, 1)
                    lock_mask = torch.maximum(
                        (ext_f >= 0.3).float() * float(step <= t_ext),
                        (sub_f >= 0.3).float() * float(step <= t_sub),
                    ).unsqueeze(1)
                    soft_m = torch.maximum(ext_f, sub_scale * sub_f) if sub_scale < 1.0 else ip["frame_mask"]
                    M_spec = (soft_m * g_b).clamp(0.0, 1.0).unsqueeze(1)
                    S_bg = stft_1d(x0_bg, win); E_cur = out["Y_ev"]
                    E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                    Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                    Y_full = torch.complex(
                        torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                        zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                    )
                    x0_tilde = istft_1d(Y_full, win); E_prev = Y_ev
                    if step == 0:
                        x = x0_tilde.unsqueeze(1); continue
                    ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                    omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                    eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                    x = ddim.reverse(x, eff_noise, t, noise, is_determin=False)
                else:
                    x = ddim.reverse(x, pred_noise, t, noise, is_determin=False)
            gens.append(x[:, 0, :].cpu().numpy())
    finally:
        plugin._stamp_one_kfix = orig_stamp
    return np.concatenate(gens, axis=0).astype(np.float32)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    HOST_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    info = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])

    tr_x = np.load(DATA / "train_ts.npy").astype(np.float32)
    va_x = np.load(DATA / "val_ts.npy").astype(np.float32)
    te_x = np.load(DATA / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(DATA / "train_text_caps.npy", allow_pickle=True)]
    va_caps = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(DATA / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_transport_regime(dict(np.load(DATA / "train_meta_gt.npz")))
    va_meta = dict(np.load(DATA / "val_meta_gt.npz"))
    te_meta = dict(np.load(DATA / "test_meta_gt.npz"))

    # 1. Qwen3 caches
    qf_tr, qm_tr = encode_qwen(tr_caps, CACHE / "train.pt", device, max_len=48)
    qf_va, qm_va = encode_qwen(va_caps, CACHE / "val.pt", device, max_len=48)
    qf_te, qm_te = encode_qwen(te_caps, CACHE / "test.pt", device, max_len=48)

    # 2. Frozen VerbalTS-Qwen3 host (50 epochs)
    host_pt = HOST_DIR / "best.pt"
    if host_pt.is_file():
        ckpt = torch.load(host_pt, map_location=device, weights_only=False)
        host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
        host.load_state_dict(ckpt["model"])
        print("Loaded cached HH-POWER-16k host:", host_pt, flush=True)
    else:
        torch.manual_seed(0); np.random.seed(0)
        diff_cfg, cond_cfg = build_configs(device_str)
        host = SynthEXVerbalTSQwen(diff_cfg, cond_cfg, qwen_dim=int(qf_tr.shape[-1]))
        tr_loader = DataLoader(TensorDataset(torch.from_numpy(np.transpose(tr_x, (0, 2, 1))), qf_tr, qm_tr), batch_size=128, shuffle=True)
        va_loader = DataLoader(TensorDataset(torch.from_numpy(np.transpose(va_x, (0, 2, 1))), qf_va, qm_va), batch_size=128, shuffle=False)
        opt = torch.optim.AdamW(host.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        tp_s = torch.arange(128, dtype=torch.float32, device=device)
        best_v = float("inf")
        for ep in range(1, 51):
            host.train(); tl = []
            for xb, fb, mb in tr_loader:
                xb, fb, mb = xb.to(device), fb.to(device), mb.to(device)
                l = host.forward_loss(xb, tp_s.unsqueeze(0).expand(xb.shape[0], -1), fb, mb)
                opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(host.parameters(), 1.0); opt.step()
                tl.append(float(l.detach()))
            sched.step()
            host.eval(); vl = []
            with torch.no_grad():
                for xb, fb, mb in va_loader:
                    xb, fb, mb = xb.to(device), fb.to(device), mb.to(device)
                    vl.append(float(host.forward_loss(xb, tp_s.unsqueeze(0).expand(xb.shape[0], -1), fb, mb)))
            vm = float(np.mean(vl))
            if vm < best_v:
                best_v = vm
                torch.save({"model": host.state_dict(), "qwen_dim": int(qf_tr.shape[-1]), "diff_cfg": diff_cfg, "cond_cfg": cond_cfg}, host_pt)
            if ep % 10 == 0 or ep == 1:
                print(f"[HHPower16k-Host] ep {ep:02d}/50 train={np.mean(tl):.4f} val={vm:.4f}", flush=True)
        ckpt = torch.load(host_pt, map_location=device, weights_only=False)
        host.load_state_dict(ckpt["model"])
    for p in host.parameters():
        p.requires_grad_(False)
    host.eval()

    # 3. Kernels
    kern_npz = build_traffic_kernels(tr_meta)
    knpz = np.load(kern_npz)
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    # 4. KernelFix training (20 epochs, 1x cache on 18k)
    plug_pt = OUT / "lsih_kfix.pt"
    torch.manual_seed(0)
    plugin = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    if plug_pt.is_file():
        plugin.load_state_dict(torch.load(plug_pt, map_location=device, weights_only=False))
        print("Loaded cached HH-POWER-16k KernelFix:", plug_pt, flush=True)
    else:
        print("Caching frozen HH-POWER-16k host latents (18k x 1, t<=20)...", flush=True)
        x0_hats, t_cache, idx_cache = cache_qwen_host_latents(host, np.transpose(tr_x, (0, 2, 1)), qf_tr, qm_tr, 20, 1, device)
        opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
        loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
        tr_flat = tr_x[:, :, 0]
        for ep in range(1, 21):
            plugin.train(); tl, tpl = [], []
            for xh_b, t_b, idx_b in loader:
                idx_np = idx_b.numpy()
                x0_gt = torch.from_numpy(tr_flat[idx_np]).to(device)
                m_time = build_time_event_mask(tr_meta, idx_np, device)
                out = plugin(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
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
                S_gt_ev = stft_1d(x0_gt)[:, 2:, :]; Y_ev = out["Y_ev"]
                M_spec = out["intent_pred"]["frame_mask"].detach().unsqueeze(1)
                denom = (M_spec.sum() * 15.0).clamp_min(1.0)
                l_spec = ((M_spec * (Y_ev.real - S_gt_ev.real).abs()).sum() + (M_spec * (Y_ev.imag - S_gt_ev.imag).abs()).sum() + (M_spec * (Y_ev.abs() - S_gt_ev.abs()).abs()).sum()) / denom
                l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
                loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_spec + 0.5 * l_bg + 0.5 * l_int + 0.5 * l_topo
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0); opt.step()
                tl.append(float(loss.detach())); tpl.append(float(l_topo.detach()))
            sched.step()
            if ep % 5 == 0 or ep == 1:
                print(f"[HHPower16k-KFix] ep {ep:02d}/20 loss={np.mean(tl):.4f} l_topo={np.mean(tpl):.4f}", flush=True)
        torch.save(plugin.state_dict(), plug_pt)

    # 5. Evaluators (trained on HH-POWER-16k train)
    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    va_c_ids, va_c_m, _ = tokenize_text(va_caps, vocab=c_v)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(15):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=256, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()

    tr_gt = extract_transport_targets(tr_meta)
    va_gt = extract_transport_targets(va_meta)
    te_gt = extract_transport_targets(te_meta)
    attr = TransportAttrEvaluator(hidden=96).to(device)
    opt_a = torch.optim.AdamW(attr.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(18):
        attr.train()
        for xb, tb, rb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(tr_gt["seg_topo"]), torch.from_numpy(tr_gt["seg_reg"])), batch_size=256, shuffle=True):
            ao = attr(xb.to(device))
            l = F.cross_entropy(ao["seg_topo_logits"].view(-1, 9), tb.to(device).view(-1)) + F.cross_entropy(ao["seg_reg_logits"].view(-1, 3), rb.to(device).view(-1))
            opt_a.zero_grad(set_to_none=True); l.backward(); opt_a.step()
    attr.eval()

    @torch.no_grad()
    def _ets(arr):
        return np.concatenate([cttp.get_ts_embedding(torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)).cpu().numpy() for i in range(0, len(arr), 256)], axis=0)

    @torch.no_grad()
    def _etxt(ids, mask):
        return np.concatenate([cttp.get_text_embedding(torch.from_numpy(ids[i : i + 256]).to(device), torch.from_numpy(mask[i : i + 256]).to(device)).cpu().numpy() for i in range(0, len(ids), 256)], axis=0)

    ref_ts, ref_txt = _ets(tr_x[:, :, 0]), _etxt(c_ids, c_m)
    mu_j, cov_j = stats(np.concatenate([ref_ts, ref_txt], axis=1))
    mu_t, cov_t = stats(ref_ts)
    va_txt = _etxt(va_c_ids, va_c_m)
    te_txt = _etxt(te_c_ids, te_c_m)

    def _eval(arr: np.ndarray, gt_arr: np.ndarray, meta_d: dict, gt_d: dict, txt_emb: np.ndarray) -> dict:
        gts = _ets(arr)
        fid = frechet_distance(mu_t, cov_t, *stats(gts))
        jftsd = frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, txt_emb], axis=1)))
        cttp_s = float(np.mean(np.sum(gts * txt_emb, axis=-1)) * 100.0)
        with torch.no_grad():
            ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
            pt = ao["seg_topo_logits"].argmax(-1).cpu().numpy()
            pr = ao["seg_reg_logits"].argmax(-1).cpu().numpy()
        accr = float(0.5 * ((pt == gt_d["seg_topo"]).mean() + (pr == gt_d["seg_reg"]).mean()))
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(gt_arr))))
        ex = compute_window_extrinsic(arr, meta_d["raw_ts"].astype(np.float32), meta_d, mu, sd, thr)
        score = accr + 0.5 * ex["Ext-Hit"] + 0.5 * ex["Seg-Acc"] - 0.5 * fid
        return {"ValScore": score, "ACF-MAE": acf_m, "FID": fid, **ex, "CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr}

    # 6. Val sweep (compact, strict val-only selection)
    locks = [(4, 1, 1.0, "4_1"), (4, -1, 0.7, "4_0s"), (2, 1, 1.0, "2_1"), (6, 2, 1.0, "6_2")]
    val_records = []
    print("\n=== HH-POWER-16K VAL SWEEP (tau_ext x diff_lock, T=0.25) ===", flush=True)
    for tau in (0.25, 0.35, 0.45):
        for t_ext, t_sub, sub_s, lname in locks:
            arr = sample_qwen_kfix(host, plugin, qf_va, qm_va, device, tau_ext=tau, t_ext=t_ext, t_sub=t_sub, sub_scale=sub_s, temp_k=0.25, seed=0)
            r = _eval(arr, va_x[:, :, 0], va_meta, va_gt, va_txt)
            cfg = {"tau_ext": tau, "t_ext": t_ext, "t_sub": t_sub, "sub_scale": sub_s, "lock": lname, "temp_k": 0.25}
            val_records.append({"cfg": cfg, "metrics": r})
            print(f"  [tau={tau:.2f} lock={lname:4s} T=0.25] Score={r['ValScore']:.4f} | ExtW={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} dSev={r['Delta-Sev']:+.3f} FID={r['FID']:.3f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    best1 = max(val_records, key=lambda x: x["metrics"]["ValScore"])["cfg"]
    for temp_k in (0.50, 1.00):
        arr = sample_qwen_kfix(host, plugin, qf_va, qm_va, device, tau_ext=best1["tau_ext"], t_ext=best1["t_ext"], t_sub=best1["t_sub"], sub_scale=best1["sub_scale"], temp_k=temp_k, seed=0)
        r = _eval(arr, va_x[:, :, 0], va_meta, va_gt, va_txt)
        cfg = {**best1, "temp_k": temp_k}
        val_records.append({"cfg": cfg, "metrics": r})
        print(f"  [tau={cfg['tau_ext']:.2f} lock={cfg['lock']:4s} T={temp_k:.2f}] Score={r['ValScore']:.4f} | ExtW={r['Ext-Hit']:.3f} Seg={r['Seg-Acc']:.3f} dSev={r['Delta-Sev']:+.3f} FID={r['FID']:.3f} CTTP={r['CTTP']:.2f} J={r['J-FTSD']:.3f} ACCR={r['ACCR-All']:.4f}", flush=True)

    wcfg = max(val_records, key=lambda x: x["metrics"]["ValScore"])["cfg"]
    print(f"\n=== HH-POWER-16K WINNER (val): {wcfg} ===", flush=True)

    # 7. Final one-shot test evaluation
    tp_s = torch.arange(128, dtype=torch.float32, device=device)
    torch.manual_seed(0)
    vs = []
    with torch.no_grad():
        for i in range(0, len(qf_te), 128):
            fb = qf_te[i : i + 128].to(device); mb = qm_te[i : i + 128].to(device)
            vs.append(host.sample_ddim((fb.shape[0], 1, 128), tp_s.unsqueeze(0).expand(fb.shape[0], -1), fb, mb)[:, 0, :].cpu().numpy())
    v0_te = np.concatenate(vs, axis=0)
    np.save(HOST_DIR / "gen_test.npy", v0_te)
    r_v0 = _eval(v0_te, te_x[:, :, 0], te_meta, te_gt, te_txt)

    win_te = sample_qwen_kfix(host, plugin, qf_te, qm_te, device, tau_ext=wcfg["tau_ext"], t_ext=wcfg["t_ext"], t_sub=wcfg["t_sub"], sub_scale=wcfg["sub_scale"], temp_k=wcfg["temp_k"], seed=0)
    np.save(OUT / "gen_test_winner.npy", win_te)
    r_win = _eval(win_te, te_x[:, :, 0], te_meta, te_gt, te_txt)

    print("\n=== HH-POWER-16K TEST (1,000, seed=0) ===", flush=True)
    print(f"  [V0    ] ACF={r_v0['ACF-MAE']:.4f} FID={r_v0['FID']:.3f} ExtW={r_v0['Ext-Hit']:.3f} SubW={r_v0['Sub-Comp']:.3f} dSev={r_v0['Delta-Sev']:+.4f} Seg={r_v0['Seg-Acc']:.3f} Amp={r_v0['Amp-MAE']:.4f} CTTP={r_v0['CTTP']:.2f} J={r_v0['J-FTSD']:.3f} ACCR={r_v0['ACCR-All']:.4f}", flush=True)
    print(f"  [WINNER] ACF={r_win['ACF-MAE']:.4f} FID={r_win['FID']:.3f} ExtW={r_win['Ext-Hit']:.3f} SubW={r_win['Sub-Comp']:.3f} dSev={r_win['Delta-Sev']:+.4f} Seg={r_win['Seg-Acc']:.3f} Amp={r_win['Amp-MAE']:.4f} CTTP={r_win['CTTP']:.2f} J={r_win['J-FTSD']:.3f} ACCR={r_win['ACCR-All']:.4f}", flush=True)

    (OUT / "results.json").write_text(json.dumps({"val_sweep": val_records, "winner_cfg": wcfg, "test_V0": r_v0, "test_winner": r_win}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
