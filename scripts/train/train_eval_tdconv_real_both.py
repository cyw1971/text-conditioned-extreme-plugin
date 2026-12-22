"""Train and evaluate Baseline TD-Conv (1D Time-Domain Residual Conv Plug-in)
across ALL 4 real-world benchmarks (Traffic, Precipitation, HH-Power, Grid-Freq)
and BOTH frozen hosts (VerbalTS Diffusion + T2S Flow Matching), 3 seeds (0, 7, 42).

Saves full 3-seed mean +/- std to outputs/real_tdconv_3seed.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2")
T2S_DIR = Path(r"D:\极值增强文本生成插件\_e4gen_ref_github\code\T2S")
for p in (
    str(T2S_DIR),
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
    str(ROOT / "scripts" / "kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from model.backbone.rectified_flow import RectifiedFlow
from plugin.lsih import build_lsih_targets, lsih_intent_loss
from plugin.stft_utils import N_FRAME
from run_gridfreq_pipeline import eval_bipolar_metrics
from run_pure_nonmorph_precip import add_ev_regime_to_meta
from run_real_3seed_eval import METRICS, SEEDS, eval_nonneg, train_evaluators
from run_t2s_real_all import pool_qwen
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import tokenize_text
from train_eval_tdconv_synthex import TDConvPlugin
from train_eval_tdconv_t2s_synthex import sample_t2s_tdconv
from train_plugin import build_time_event_mask
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj
from train_verbalts_host import SynthEXVerbalTS
from train_verbalts_qwen_host import SynthEXVerbalTSQwen

OUT_JSON = ROOT / "outputs" / "real_tdconv_3seed.json"
OUT_DIR = ROOT / "outputs" / "tdconv_real"


@torch.no_grad()
def cache_verbalts_endpoints_real(
    host, tr_x: np.ndarray, qf_all: torch.Tensor, qm_all: torch.Tensor,
    is_qwen: bool, caps: list[str] | None, vocab: dict | None,
    t_max: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    host.eval()
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    if not is_qwen:
        ids_all, mask_all, _ = tokenize_text(caps, vocab=vocab)
    N = len(tr_x)
    x0_hats, ts, idxs = [], [], []
    rng = torch.Generator(device=device).manual_seed(0)
    for i in range(0, N, 256):
        xb = torch.from_numpy(tr_x[i : i + 256]).to(device).unsqueeze(1)  # (B, 1, 128)
        B = xb.shape[0]
        t = torch.randint(0, t_max + 1, (B,), generator=rng, device=device, dtype=torch.long)
        noise = torch.randn(xb.shape, generator=rng, device=device)
        ab = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
        omab = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1)
        xt = ab * xb + omab * noise
        tp = tp_single.unsqueeze(0).expand(B, -1)
        if is_qwen:
            tokens, pad = host.attr_en(qf_all[i : i + 256].to(device), qm_all[i : i + 256].to(device))
        else:
            tokens, pad = host.attr_en(
                torch.from_numpy(ids_all[i : i + 256]).to(device),
                torch.from_numpy(mask_all[i : i + 256]).to(device),
            )
        attr_emb = host.cond_projector(tokens, t, pad)
        pn, _ = host.generator.predict_noise(xt, tp, attr_emb, t)
        x0_hat = ddim.predict_x0(xt, pn, t)[:, 0, :]
        x0_hats.append(x0_hat.cpu())
        ts.append(t.cpu())
        idxs.append(torch.arange(i, i + B, dtype=torch.long))
    return torch.cat(x0_hats, dim=0), torch.cat(ts, dim=0), torch.cat(idxs, dim=0)


@torch.no_grad()
def cache_t2s_endpoints_real(
    thost: T2SWithQwenProj, ae: T2SVQVAE, tr_x: np.ndarray, pooled_emb: torch.Tensor,
    t_max: int, device: torch.device, steps: int = 50, cfg_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    thost.eval(); ae.eval()
    N = len(tr_x)
    x0_hats, ts, idxs = [], [], []
    rng = torch.Generator(device=device).manual_seed(0)
    for i in range(0, N, 256):
        xb = torch.from_numpy(tr_x[i : i + 256]).to(device)
        B = xb.shape[0]
        z1, _ = ae.encoder(xb)
        z0 = torch.randn(z1.shape, generator=rng, device=device)
        t_int = torch.randint(1, t_max + 1, (B,), generator=rng, device=device, dtype=torch.long)
        t_rf = 1.0 - t_int.float() / float(steps)
        zt = (1.0 - t_rf.view(B, 1, 1)) * z0 + t_rf.view(B, 1, 1) * z1
        eb = pooled_emb[i : i + 256].to(device)
        v_c = thost(zt, t_rf, eb)
        if cfg_scale != 1.0:
            v_u = thost(zt, t_rf, None)
            v = v_u + cfg_scale * (v_c - v_u)
        else:
            v = v_c
        z1_hat = zt + (1.0 - t_rf.view(B, 1, 1)) * v
        x0_hat, _ = ae.decoder(z1_hat, length=128)
        if x0_hat.ndim == 1:
            x0_hat = x0_hat.unsqueeze(0)
        x0_hats.append(x0_hat.cpu())
        ts.append(t_int.cpu())
        idxs.append(torch.arange(i, i + B, dtype=torch.long))
    return torch.cat(x0_hats, dim=0), torch.cat(ts, dim=0), torch.cat(idxs, dim=0)


def train_tdconv(
    x0_hats: torch.Tensor, t_cache: torch.Tensor, idx_cache: torch.Tensor,
    tr_x: np.ndarray, tr_meta: dict, qf_tr: torch.Tensor, qm_tr: torch.Tensor,
    device: torch.device, epochs: int = 15, tag: str = "",
) -> TDConvPlugin:
    torch.manual_seed(0)
    plugin = TDConvPlugin(txt_in_dim=int(qf_tr.shape[-1]), d_model=64, n_steps=50, n_segments=3).to(device)
    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    for ep in range(1, epochs + 1):
        plugin.train()
        tot_l = []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x[idx_np]).to(device)
            m_time = build_time_event_mask(tr_meta, idx_np, device)
            out = plugin(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
            tgt = build_lsih_targets(tr_meta, idx_np, "segment", 3, N_FRAME, device)
            l_int = lsih_intent_loss(out["intent_pred"], tgt)
            x0_tilde = out["x0_tilde"]
            l_wav = (m_time * (x0_tilde - x0_gt).abs()).sum() / m_time.sum().clamp_min(1.0)
            m_diff = m_time[:, 1:] * m_time[:, :-1]
            l_diff = (m_diff * ((x0_tilde[:, 1:] - x0_tilde[:, :-1]) - (x0_gt[:, 1:] - x0_gt[:, :-1])).abs()).sum() / m_diff.sum().clamp_min(1.0)
            has_ext = (tgt["r_gt"] == 2).any(dim=1).float()
            l_ext_pk = (has_ext * ((x0_tilde.abs() * m_time).amax(dim=1) - (x0_gt.abs() * m_time).amax(dim=1)).abs()).sum() / has_ext.sum().clamp_min(1.0)
            l_bg = ((1.0 - m_time) * (x0_tilde - xh_b.to(device)) ** 2).sum() / (1.0 - m_time).sum().clamp_min(1.0)
            loss = l_wav + 0.5 * l_diff + 0.5 * l_ext_pk + 0.5 * l_bg + 0.5 * l_int
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
        sched.step()
        if ep == epochs or ep == 1:
            print(f"  [{tag}] ep {ep:02d}/{epochs} loss={np.mean(tot_l):.4f}", flush=True)
    plugin.eval()
    return plugin


@torch.no_grad()
def sample_verbalts_tdconv_real(
    host, plugin: TDConvPlugin, qf_all: torch.Tensor, qm_all: torch.Tensor,
    device: torch.device, is_qwen: bool, caps: list[str] | None, vocab: dict | None, seed: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval(); plugin.eval()
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)
    if not is_qwen:
        ids_all, mask_all, _ = tokenize_text(caps, vocab=vocab)
    gens = []
    for i in range(0, len(qf_all), 128):
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = qf.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        if is_qwen:
            tokens, pad = host.attr_en(qf, qm)
        else:
            tokens, pad = host.attr_en(
                torch.from_numpy(ids_all[i : i + 128]).to(device),
                torch.from_numpy(mask_all[i : i + 128]).to(device),
            )
        x = torch.randn((B, 1, 128), device=device)
        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pn, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(x, pn, t)[:, 0, :]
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
                x = ddim.reverse(x, pn, t, noise, is_determin=False)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def summarize(per_seed: list[dict]) -> dict:
    return {
        "per_seed": per_seed,
        "mean": {m: float(np.mean([d[m] for d in per_seed])) for m in METRICS},
        "std": {m: float(np.std([d[m] for d in per_seed], ddof=0)) for m in METRICS},
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ds_configs = [
        {
            "name": "Traffic",
            "data_dir": ROOT / "data/traffic-18k",
            "qcache_tr": "qwen_cache/train.pt",
            "qcache_te": "qwen_cache/test.pt",
            "is_precip": False, "is_bipolar": False, "clip_zero": False,
            "v_host": ROOT / "outputs/traffic18k_verbalts_host/best.pt",
            "t_dir": ROOT / "outputs/t2s_real/traffic_18k",
            "t_cfg": {"cfg_scale": 1.5, "t_on": 12, "lam": 1.0, "k_scale": 5.0, "clip_zero": True},
        },
        {
            "name": "Precipitation",
            "data_dir": ROOT / "data/trace-precip",
            "qcache_tr": "qwen_cache_pure/train6k.pt",
            "qcache_te": "qwen_cache_pure/test1k.pt",
            "is_precip": True, "is_bipolar": False, "clip_zero": True,
            "v_host": ROOT / "outputs/trace_verbalts_host/best.pt",
            "t_dir": ROOT / "outputs/t2s_real/precipitation_16k",
            "t_cfg": {"cfg_scale": 1.0, "t_on": 30, "lam": 1.0, "k_scale": 5.0, "clip_zero": True},
        },
        {
            "name": "HH-Power",
            "data_dir": ROOT / "data/hh-power-16k",
            "qcache_tr": "qwen_cache/train.pt",
            "qcache_te": "qwen_cache/test.pt",
            "is_precip": False, "is_bipolar": False, "clip_zero": False,
            "v_host": ROOT / "outputs/hh_power_verbalts_host/best.pt",
            "t_dir": ROOT / "outputs/t2s_real/hh_power_16k",
            "t_cfg": {"cfg_scale": 1.0, "t_on": 12, "lam": 1.0, "k_scale": 5.0, "clip_zero": True},
        },
        {
            "name": "Grid-Freq",
            "data_dir": ROOT / "data/grid-freq-16k",
            "qcache_tr": "qwen_cache/train.pt",
            "qcache_te": "qwen_cache/test.pt",
            "is_precip": False, "is_bipolar": True, "clip_zero": False,
            "v_host": ROOT / "outputs/gridfreq16k_verbalts_host/best.pt",
            "t_dir": ROOT / "outputs/t2s_real/grid_freq_16k",
            "t_cfg": {"cfg_scale": 1.0, "t_on": 12, "lam": 1.0, "k_scale": 5.0, "clip_zero": False},
        },
    ]

    all_res = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.is_file() else {}
    for cfg in ds_configs:
        name = cfg["name"]
        if name in all_res:
            print(f"\n=== {name} (cached, skipping) ===", flush=True)
            continue
        ddir = cfg["data_dir"]
        print(f"\n================ {name} TD-Conv (VerbalTS + T2S, 3 seeds) ================", flush=True)
        info = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
        mu, sd, thr = float(info["mu"]), float(info["sd"]), float(info["raw_threshold"])
        tr_x = np.load(ddir / "train_ts.npy").astype(np.float32)
        te_x = np.load(ddir / "test_ts.npy").astype(np.float32)
        tr_caps = [str(c) for c in np.load(ddir / "train_text_caps.npy", allow_pickle=True)]
        te_caps = [str(c) for c in np.load(ddir / "test_text_caps.npy", allow_pickle=True)]
        if cfg["is_precip"]:
            tr_meta = add_ev_regime_to_meta(dict(np.load(ddir / "train_meta_gt.npz")))
        else:
            tr_meta = add_transport_regime(dict(np.load(ddir / "train_meta_gt.npz")))
        te_meta = dict(np.load(ddir / "test_meta_gt.npz"))
        qc_tr = torch.load(ddir / cfg["qcache_tr"], map_location="cpu", weights_only=False)
        qc_te = torch.load(ddir / cfg["qcache_te"], map_location="cpu", weights_only=False)
        qf_tr, qm_tr = qc_tr["feats"], qc_tr["masks"]
        qf_te, qm_te = qc_te["feats"], qc_te["masks"]

        cttp, attr, _ets, mu_j, cov_j, te_txt, te_ids, te_m, te_gt = train_evaluators(
            tr_x, tr_caps, te_caps, tr_meta, te_meta, device
        )

        def eval_arr_ds(arr, do_clip):
            if cfg["is_bipolar"]:
                r = eval_bipolar_metrics(arr, te_x[:, :, 0], te_meta, te_gt, cttp, attr, te_ids, te_m, mu, sd, thr, device)
                return {m: float(r[m]) for m in METRICS}
            return eval_nonneg(arr, te_meta, te_gt, _ets, attr, mu_j, cov_j, te_txt, mu, sd, thr, do_clip, device)

        tr_flat = tr_x[:, :, 0]
        n_tr = len(qf_tr)
        tr_flat_q = tr_flat[:n_tr]
        tr_caps_q = tr_caps[:n_tr]
        tr_meta_q = {k: v[:n_tr] if isinstance(v, np.ndarray) and len(v) == len(tr_flat) else v for k, v in tr_meta.items()}
        ds_out = {}

        # --- 1. VerbalTS + TD-Conv ---
        is_qwen = (name != "Precipitation")
        hckpt = torch.load(cfg["v_host"], map_location=device, weights_only=False)
        if is_qwen:
            vhost = SynthEXVerbalTSQwen(hckpt["diff_cfg"], hckpt["cond_cfg"], qwen_dim=hckpt.get("qwen_dim", 1024)).to(device)
            v_vocab = None
        else:
            vhost = SynthEXVerbalTS(hckpt["diff_cfg"], hckpt["cond_cfg"], vocab_size=len(hckpt["vocab"])).to(device)
            v_vocab = hckpt["vocab"]
        vhost.load_state_dict(hckpt["model"]); vhost.eval()
        for p in vhost.parameters():
            p.requires_grad_(False)

        vx0, vt, vidx = cache_verbalts_endpoints_real(vhost, tr_flat_q, qf_tr, qm_tr, is_qwen, None if is_qwen else tr_caps_q, v_vocab, 20, device)
        vplug = train_tdconv(vx0, vt, vidx, tr_flat_q, tr_meta_q, qf_tr, qm_tr, device, epochs=15, tag=f"{name}-VerbalTS")
        v_seeds = []
        for s in SEEDS:
            arr = sample_verbalts_tdconv_real(vhost, vplug, qf_te, qm_te, device, is_qwen, None if is_qwen else te_caps, v_vocab, seed=s)
            v_seeds.append(eval_arr_ds(arr, cfg["clip_zero"]))
        ds_out["VerbalTS"] = summarize(v_seeds)
        vm, vs = ds_out["VerbalTS"]["mean"], ds_out["VerbalTS"]["std"]
        print(f"  [VerbalTS + TD-Conv] CTTP={vm['CTTP']:.2f}±{vs['CTTP']:.2f} | J={vm['J-FTSD']:.3f}±{vs['J-FTSD']:.3f} | ACCR={vm['ACCR-All']:.4f}±{vs['ACCR-All']:.4f} | Ext={vm['Ext-Hit']:.3f}±{vs['Ext-Hit']:.3f} | Seg={vm['Seg-Acc']:.3f}±{vs['Seg-Acc']:.3f} | Amp={vm['Amp-MAE']:.4f}±{vs['Amp-MAE']:.4f}", flush=True)

        # --- 2. T2S + TD-Conv ---
        tdir = cfg["t_dir"]
        tc = cfg["t_cfg"]
        tcfg_ae = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
        ae = T2SVQVAE(tcfg_ae).to(device)
        ae.load_state_dict(torch.load(tdir / "lavae.pt", map_location=device, weights_only=False))
        ae.eval()
        for p in ae.parameters():
            p.requires_grad_(False)
        dckpt = torch.load(tdir / "best_dit.pt", map_location=device, weights_only=False)
        thost = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
        thost.load_state_dict(dckpt["model"]); thost.eval()
        for p in thost.parameters():
            p.requires_grad_(False)
        steps = int(dckpt.get("steps", 50))
        emb_tr = pool_qwen(qf_tr, qm_tr)
        emb_te = pool_qwen(qf_te, qm_te)

        tx0, tt, tidx = cache_t2s_endpoints_real(thost, ae, tr_flat_q, emb_tr, tc["t_on"], device, steps=steps, cfg_scale=tc["cfg_scale"])
        tplug = train_tdconv(tx0, tt, tidx, tr_flat_q, tr_meta_q, qf_tr, qm_tr, device, epochs=15, tag=f"{name}-T2S")
        t_seeds = []
        for s in SEEDS:
            arr = sample_t2s_tdconv(thost, ae, tplug, emb_te, qf_te, qm_te, steps, tc["cfg_scale"], tc["t_on"], device, lam=tc["lam"], k_scale=tc["k_scale"], seed=s)
            t_seeds.append(eval_arr_ds(arr, tc["clip_zero"]))
        ds_out["T2S"] = summarize(t_seeds)
        tm, ts = ds_out["T2S"]["mean"], ds_out["T2S"]["std"]
        print(f"  [T2S      + TD-Conv] CTTP={tm['CTTP']:.2f}±{ts['CTTP']:.2f} | J={tm['J-FTSD']:.3f}±{ts['J-FTSD']:.3f} | ACCR={tm['ACCR-All']:.4f}±{ts['ACCR-All']:.4f} | Ext={tm['Ext-Hit']:.3f}±{ts['Ext-Hit']:.3f} | Seg={tm['Seg-Acc']:.3f}±{ts['Seg-Acc']:.3f} | Amp={tm['Amp-MAE']:.4f}±{ts['Amp-MAE']:.4f}", flush=True)

        all_res[name] = ds_out
        OUT_JSON.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    print("\nSaved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
