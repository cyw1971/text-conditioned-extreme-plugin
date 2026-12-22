"""Option A: Fast zero-retrain test of space-aligned AWFG on matched T2S precipitation_16k (cfg=1.0, seed=0)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(ROOT / "src"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
    str(ROOT / "scripts" / "kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_tcep_bench import acf_vec
from eval_trace_tcep import extract_trace_targets
from eval_transport_cttp_accr import TransportAttrEvaluator, frechet_distance, stats
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_pure_nonmorph_precip import add_ev_regime_to_meta, encode_qwen
from run_t2s_real_all import pool_qwen, sample_t2s_v0
from sweep_feedback_and_tca import _mainlobe_proj
from synthex.eval_models import SynthEXCTTP, tokenize_text
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_t2s_synthex import RectifiedFlow, T2SVQVAE, T2SWithQwenProj
from tune_t2s_real_val import compute_window_extrinsic, make_gain_stamp


@torch.no_grad()
def sample_t2s_precip_aligned(
    host, ae, plugin, pooled, qf_all, qm_all, device,
    t_on: int, gate_space: str, lam: float, k_scale: float,
    cfg_scale: float = 1.0, kappa_g: float = 1.3, tau_ext: float = 0.35,
    t_ext: int = 2, t_sub: int = 1, temp_k: float = 0.5, steps: int = 50, seed: int = 0, use_mainlobe: bool = True,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    rf = RectifiedFlow()
    host.eval(); ae.eval(); plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = tau_ext
    plugin.tau_sub = tau_ext
    win = make_hann(device)
    orig_stamp = plugin._stamp_one_kfix
    plugin._stamp_one_kfix = make_gain_stamp(plugin, temp_k, kappa_g)
    gens, gammas = [], []
    try:
        for i in range(0, len(pooled), 128):
            eb = pooled[i : i + 128].to(device)
            qf = qf_all[i : i + 128].to(device)
            qm = qm_all[i : i + 128].to(device)
            B = eb.shape[0]
            z_t = torch.randn((B, 64, 30), device=device)
            E_prev = None
            x_final = None
            for j in range(steps):
                t_rf = j / float(steps)
                t_step_int = int(round((1.0 - t_rf) * steps))
                t_vec = torch.full((B,), t_rf, device=device)
                t_idx = torch.full((B,), min(t_step_int, steps - 1), device=device, dtype=torch.long)
                v = host(z_t, t_vec, eb) if cfg_scale == 1.0 else (
                    host(z_t, t_vec, None) + cfg_scale * (host(z_t, t_vec, eb) - host(z_t, t_vec, None))
                )
                v_step = v

                if t_step_int <= t_on:
                    z1_hat = z_t + (1.0 - t_rf) * v
                    x0_hat, _ = ae.decoder(z1_hat, length=128)
                    if x0_hat.ndim == 1:
                        x0_hat = x0_hat.unsqueeze(0)
                    S_bg = stft_1d(x0_hat, win)
                    out = plugin(x0_hat, t_idx, qf, qm)
                    ip = out["intent_pred"]
                    smasks = ip["seg_frame_masks"]
                    rp = ip["regime_probs"]
                    is_ext_seg = (rp[:, :, 2] >= tau_ext).float() * ip["active_prob"]
                    is_sub_seg = ((rp[:, :, 1] >= tau_ext) & (rp[:, :, 2] < tau_ext)).float() * ip["active_prob"]
                    ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                    sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                    g_b = ip["g_txt_prob"].view(B, 1)
                    lock_mask = torch.maximum(
                        (ext_f >= 0.3).float() * float(t_step_int <= t_ext),
                        (sub_f >= 0.3).float() * float(t_step_int <= t_sub),
                    ).unsqueeze(1)
                    M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)
                    E_cur = out["Y_ev"]
                    E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                    Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                    Y_full = torch.complex(
                        torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
                        zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
                    )
                    x_istft = istft_1d(Y_full, win)
                    x0_tilde = _mainlobe_proj(x_istft, x0_hat) if use_mainlobe else x_istft
                    E_prev = Y_ev
                    x_final = x0_tilde

                    if (1.0 - t_rf) > 1e-3 and gate_space != "none":
                        z1_tilde, _ = ae.encoder(x0_tilde)
                        v_eff = (z1_tilde - z_t) / max(1.0 - t_rf, 1e-3)
                        if gate_space == "fixed":
                            gamma = torch.full((B, 1, 1), lam, device=device, dtype=z_t.dtype)
                        elif gate_space == "x_all":
                            d = ((x0_tilde - x0_hat) ** 2).mean(dim=1)
                            gamma = (lam * (1.0 - torch.exp(-k_scale * d))).view(B, 1, 1).clamp(0.0, 1.0)
                        elif gate_space == "latent_z":
                            d = ((z1_tilde - z1_hat) ** 2).mean(dim=(1, 2))
                            gamma = (lam * (1.0 - torch.exp(-k_scale * d))).view(B, 1, 1).clamp(0.0, 1.0)
                        elif gate_space == "latent_z_active":
                            m_z = F.interpolate(M_spec, size=30, mode="linear", align_corners=False)
                            m_z = F.max_pool1d(m_z, kernel_size=3, stride=1, padding=1)
                            d = (((z1_tilde - z1_hat) ** 2) * m_z).sum(dim=(1, 2)) / (64.0 * m_z.sum(dim=(1, 2)).clamp_min(1.0))
                            gamma = (lam * (1.0 - torch.exp(-k_scale * d))).view(B, 1, 1).clamp(0.0, 1.0)
                        elif gate_space == "event_x":
                            m_time = F.interpolate(M_spec, size=128, mode="linear", align_corners=False).squeeze(1)
                            d = (((x0_tilde - x0_hat) ** 2) * m_time).sum(dim=1) / m_time.sum(dim=1).clamp_min(1.0)
                            gamma = (lam * (1.0 - torch.exp(-k_scale * d))).view(B, 1, 1).clamp(0.0, 1.0)
                        else:
                            raise ValueError(gate_space)
                        gammas.append(float(gamma.mean().item()))
                        v_step = (1.0 - gamma) * v + gamma * v_eff

                z_t = rf.euler(z_t, v_step, 1.0 / steps)

            if x_final is None:
                x_final, _ = ae.decoder(z_t, length=128)
                if x_final.ndim == 1:
                    x_final = x_final.unsqueeze(0)
            gens.append(x_final.cpu().numpy())
    finally:
        plugin._stamp_one_kfix = orig_stamp
    return np.concatenate(gens, axis=0).astype(np.float32), float(np.mean(gammas)) if gammas else 0.0


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT / "data" / "trace-precip"
    save_dir = ROOT / "outputs" / "t2s_real" / "precipitation_16k"
    info = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])

    tr_x = np.load(data_dir / "train_ts.npy").astype(np.float32)
    te_x = np.load(data_dir / "test_ts.npy").astype(np.float32)
    tr_caps = [str(c) for c in np.load(data_dir / "train_text_caps.npy", allow_pickle=True)]
    te_caps = [str(c) for c in np.load(data_dir / "test_text_caps.npy", allow_pickle=True)]
    tr_meta = add_ev_regime_to_meta(dict(np.load(data_dir / "train_meta_gt.npz")))
    te_meta = dict(np.load(data_dir / "test_meta_gt.npz"))
    qf_te, qm_te = encode_qwen(te_caps, data_dir / "qwen_cache_aug" / "test1k.pt", device, max_len=64)
    emb_te = pool_qwen(qf_te, qm_te)

    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(save_dir / "lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    ckpt = torch.load(save_dir / "best_dit.pt", map_location=device, weights_only=False)
    host = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    host.load_state_dict(ckpt["model"])
    host.eval()

    knpz = np.load(ROOT / "outputs" / "trace_kernels" / "unit_kernels_15x9.npz")
    bs = compute_bin_std(tr_meta["r_gt"], device)
    kt = knpz["topo"] if "topo" in knpz else np.ones(len(knpz["kernels_real"]), dtype=np.int64)
    plug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=kt, bin_std=bs, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    plug.load_state_dict(torch.load(save_dir / "lsih_kfix_t2s.pt", map_location=device, weights_only=False))
    plug.eval()

    torch.manual_seed(0)
    c_ids, c_m, c_v = tokenize_text(tr_caps)
    te_c_ids, te_c_m, _ = tokenize_text(te_caps, vocab=c_v)
    cttp = SynthEXCTTP(vocab_size=len(c_v), emb_dim=128, hidden=128).to(device)
    opt_c = torch.optim.AdamW(cttp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(15):
        cttp.train()
        for xb, ib, mb in DataLoader(TensorDataset(torch.from_numpy(tr_x[:, :, 0]), torch.from_numpy(c_ids), torch.from_numpy(c_m)), batch_size=256, shuffle=True, drop_last=True):
            l, _, _ = cttp(xb.to(device), ib.to(device), mb.to(device))
            opt_c.zero_grad(set_to_none=True); l.backward(); opt_c.step()
    cttp.eval()
    tr_gt, te_gt = extract_trace_targets(tr_meta), extract_trace_targets(te_meta)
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
    te_txt = _etxt(te_c_ids, te_c_m)

    @torch.no_grad()
    def _eval(arr: np.ndarray) -> dict:
        raw = np.maximum(arr * sd + mu, 0.0)
        arr = (raw - mu) / sd
        gts = _ets(arr)
        cttp_s = float(np.mean(np.sum(gts * te_txt, axis=1)) * 100.0)
        jftsd = float(frechet_distance(mu_j, cov_j, *stats(np.concatenate([gts, te_txt], axis=1))))
        fid = float(frechet_distance(mu_t, cov_t, *stats(gts)))
        ao = attr(torch.from_numpy(arr.astype(np.float32)).to(device))
        accr = float(0.5 * ((ao["seg_topo_logits"].argmax(-1).cpu().numpy() == te_gt["seg_topo"]).mean() + (ao["seg_reg_logits"].argmax(-1).cpu().numpy() == te_gt["seg_reg"]).mean()))
        acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(te_x[:, :, 0]))))
        ex = compute_window_extrinsic(arr, te_meta["raw_ts"].astype(np.float32), te_meta, mu, sd, thr)
        return {"ACF-MAE": acf_m, "FID": fid, **ex, "CTTP": cttp_s, "J-FTSD": jftsd, "ACCR-All": accr}

    cfgs = [
        ("t12_fixed_0.0", 12, "none", 0.0, 1.0),
        ("t20_fixed_1.0", 20, "fixed", 1.0, 1.0),
        ("t30_z_l1.0_k200", 30, "latent_z", 1.0, 200.0),
        ("t30_za_l1.0_k25", 30, "latent_z_active", 1.0, 25.0),
        ("t30_za_l1.0_k50", 30, "latent_z_active", 1.0, 50.0),
        ("t30_za_l1.0_k100", 30, "latent_z_active", 1.0, 100.0),
        ("t30_za_l1.0_k200", 30, "latent_z_active", 1.0, 200.0),
    ]
    print("\n=== Option A: T2S precipitation_16k (test, cfg=1.0, MainLobe+clip>=0) ===", flush=True)
    v0_te = sample_t2s_v0(host, ae, emb_te, device, steps=50, cfg_scale=1.0, seed=0)
    r_v0 = _eval(v0_te)
    print(f"  [Host              ]         | ACF={r_v0['ACF-MAE']:.4f} FID={r_v0['FID']:.3f} Ext={r_v0['Ext-Hit']:.3f} Seg={r_v0['Seg-Acc']:.3f} CTTP={r_v0['CTTP']:.2f} J={r_v0['J-FTSD']:.3f} ACCR={r_v0['ACCR-All']:.4f}", flush=True)
    res = {"Host": r_v0}
    for tag, t_on, gsp, lam, k in cfgs:
        arr, mg = sample_t2s_precip_aligned(host, ae, plug, emb_te, qf_te, qm_te, device, t_on, gsp, lam, k)
        m = _eval(arr)
        m["mean_gamma"] = mg
        res[tag] = m
        print(f"  [{tag:18s}] g={mg:.3f} | ACF={m['ACF-MAE']:.4f} FID={m['FID']:.3f} Ext={m['Ext-Hit']:.3f} Seg={m['Seg-Acc']:.3f} CTTP={m['CTTP']:.2f} J={m['J-FTSD']:.3f} ACCR={m['ACCR-All']:.4f}", flush=True)

    out_p = save_dir / "precip_aligned_awfg.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
