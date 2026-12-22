"""Train and evaluate Vanilla TD-Conv (standard 1D time-domain residual conv plug-in
WITHOUT SpecEX's LSIH intent head and WITHOUT SpecEX's AWFG multi-step closed-loop write-back)
on:
  1. SynthExt T2S (4 splits x 3 seeds) -> outputs/synthex_vanilla_tdconv_t2s_3seed.json
  2. All 4 real-world benchmarks (Traffic, Precipitation, HH-Power, Grid-Freq)
     x BOTH hosts (VerbalTS + T2S) x 3 seeds -> outputs/real_vanilla_tdconv_3seed.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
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

from eval_tcep_bench_v1 import compute_extrinsic_physics
from model.backbone.rectified_flow import RectifiedFlow
from run_gridfreq_pipeline import eval_bipolar_metrics
from run_pure_nonmorph_precip import add_ev_regime_to_meta
from run_real_3seed_eval import METRICS as REAL_METRICS, SEEDS, eval_nonneg, train_evaluators
from run_synthex_unified_both import cache_t2s_endpoints, eval_arr
from run_t2s_real_all import pool_qwen
from run_transport_lsih_unified import add_transport_regime
from synthex.eval_models import tokenize_text
from train_eval_tdconv_real_both import cache_t2s_endpoints_real, cache_verbalts_endpoints_real, summarize
from train_eval_vanilla_tdconv import VanillaTDConvPlugin
from train_t2s_synthex import T2SVQVAE, T2SWithQwenProj, load_pooled_qwen
from train_verbalts_host import SynthEXVerbalTS
from train_verbalts_qwen_host import SynthEXVerbalTSQwen

SYN_SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")
SYN_METRICS = ("CTTP", "J-FTSD", "ACCR-All", "Extreme-Hit", "ACCR-Seg", "Amp-MAE")
OUT_SYN_T2S = ROOT / "outputs" / "synthex_vanilla_tdconv_t2s_3seed.json"
OUT_REAL = ROOT / "outputs" / "real_vanilla_tdconv_3seed.json"


def train_vanilla_tdconv(
    x0_hats: torch.Tensor,
    t_cache: torch.Tensor,
    idx_cache: torch.Tensor,
    tr_x: np.ndarray,
    qf_tr: torch.Tensor,
    qm_tr: torch.Tensor,
    device: torch.device,
    epochs: int = 15,
    tag: str = "",
) -> VanillaTDConvPlugin:
    torch.manual_seed(0)
    plugin = VanillaTDConvPlugin(txt_in_dim=int(qf_tr.shape[-1]), d_model=64, n_steps=50).to(device)
    opt = torch.optim.AdamW(plugin.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x0_hats, t_cache, idx_cache), batch_size=128, shuffle=True)
    for ep in range(1, epochs + 1):
        plugin.train()
        tot_l = []
        for xh_b, t_b, idx_b in loader:
            idx_np = idx_b.numpy()
            x0_gt = torch.from_numpy(tr_x[idx_np]).to(device)
            x0_tilde = plugin(xh_b.to(device), t_b.to(device), qf_tr[idx_np].to(device), qm_tr[idx_np].to(device))
            loss = F.l1_loss(x0_tilde, x0_gt) + 0.5 * F.mse_loss(x0_tilde, x0_gt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plugin.parameters(), 1.0)
            opt.step()
            tot_l.append(float(loss.detach()))
        sched.step()
        if ep == 1 or ep == epochs:
            print(f"  [{tag}] ep {ep:02d}/{epochs} loss={np.mean(tot_l):.4f}", flush=True)
    plugin.eval()
    return plugin


@torch.no_grad()
def sample_t2s_vanilla(
    host: T2SWithQwenProj,
    ae: T2SVQVAE,
    plugin: VanillaTDConvPlugin,
    pooled_emb: torch.Tensor,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    steps: int,
    cfg_scale: float,
    device: torch.device,
    seed: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval(); ae.eval(); plugin.eval()
    rf = RectifiedFlow()
    gens = []
    for i in range(0, len(pooled_emb), 128):
        eb = pooled_emb[i : i + 128].to(device)
        qf = qf_all[i : i + 128].to(device)
        qm = qm_all[i : i + 128].to(device)
        B = eb.shape[0]
        z_t = torch.randn((B, 64, 30), device=device)
        for j in range(steps):
            t_rf = j / float(steps)
            t_vec = torch.full((B,), t_rf, device=device)
            v_c = host(z_t, t_vec, eb)
            if cfg_scale != 1.0:
                v_u = host(z_t, t_vec, None)
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = v_c
            z_t = rf.euler(z_t, v, 1.0 / steps)
        x0_hat, _ = ae.decoder(z_t, length=128)
        if x0_hat.ndim == 1:
            x0_hat = x0_hat.unsqueeze(0)
        t_idx = torch.ones((B,), device=device, dtype=torch.long)
        x0_tilde = plugin(x0_hat, t_idx, qf, qm)
        gens.append(x0_tilde.cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


@torch.no_grad()
def sample_verbalts_vanilla_real(
    host,
    plugin: VanillaTDConvPlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    device: torch.device,
    is_qwen: bool,
    caps: list[str] | None,
    vocab: dict | None,
    seed: int,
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
            if step == 0:
                x0_hat = ddim.predict_x0(x, pn, t)[:, 0, :]
                x = plugin(x0_hat, t, qf, qm).unsqueeze(1)
            else:
                x = ddim.reverse(x, pn, t, noise, is_determin=False)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def run_synthex_t2s(device: torch.device) -> None:
    if OUT_SYN_T2S.is_file():
        print("SynthExt T2S Vanilla TD-Conv already exists, skipping.", flush=True)
        return
    print("\n================ SynthExt T2S Vanilla TD-Conv (3 seeds) ================", flush=True)
    data_dir = ROOT / "data" / "synth-ex"
    qdir = data_dir / "qwen_cache"
    tr_x = np.squeeze(np.load(data_dir / "train_ts.npy")).astype(np.float32)
    q_tr = torch.load(qdir / "train.pt", map_location="cpu", weights_only=False)

    cfg = SimpleNamespace(block_hidden_size=128, num_residual_layers=2, res_hidden_size=64, embedding_dim=64)
    ae = T2SVQVAE(cfg).to(device)
    ae.load_state_dict(torch.load(ROOT / "outputs/t2s_qwen_host/lavae.pt", map_location=device, weights_only=False))
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    dckpt = torch.load(ROOT / "outputs/t2s_qwen_host/best_dit.pt", map_location=device, weights_only=False)
    thost = T2SWithQwenProj(qwen_dim=1024, d_model=128).to(device)
    thost.load_state_dict(dckpt["model"]); thost.eval()
    for p in thost.parameters():
        p.requires_grad_(False)
    steps = int(dckpt.get("steps", 50))
    cfg_scale = float(dckpt.get("cfg_scale", 3.0))

    tr_pooled = load_pooled_qwen("train")
    x0_hats, t_cache, idx_cache = cache_t2s_endpoints(thost, ae, tr_x, tr_pooled, 20, 1, device, steps=steps, cfg_scale=cfg_scale)
    plugin = train_vanilla_tdconv(x0_hats, t_cache, idx_cache, tr_x, q_tr["feats"], q_tr["masks"], device, epochs=20, tag="SynthExt-T2S")

    summary = {}
    for sp in SYN_SPLITS:
        qc_te = torch.load(qdir / f"{sp}.pt", map_location="cpu", weights_only=False)
        gt_sp = np.squeeze(np.load(data_dir / f"{sp}_ts.npy")).astype(np.float32)
        meta_sp = dict(np.load(data_dir / f"{sp}_meta_gt.npz"))
        te_pooled = load_pooled_qwen(sp)
        per_seed = []
        for s in SEEDS:
            arr = sample_t2s_vanilla(thost, ae, plugin, te_pooled, qc_te["feats"], qc_te["masks"], steps, cfg_scale, device, s)
            r = eval_arr(arr, sp, device)
            ex = compute_extrinsic_physics(arr, gt_sp, meta_sp)
            r["Amp-MAE"] = float(ex["Amp-MAE"])
            per_seed.append({m: float(r[m]) for m in SYN_METRICS})
        m = {k: float(np.mean([d[k] for d in per_seed])) for k in SYN_METRICS}
        sd = {k: float(np.std([d[k] for d in per_seed], ddof=0)) for k in SYN_METRICS}
        summary[sp] = {"per_seed": per_seed, "mean": m, "std": sd}
        print(
            f"  [{sp:14s}] CTTP={m['CTTP']:.2f}±{sd['CTTP']:.2f} | J={m['J-FTSD']:.3f}±{sd['J-FTSD']:.3f} | "
            f"ACCR={m['ACCR-All']:.4f}±{sd['ACCR-All']:.4f} | Ext={m['Extreme-Hit']:.3f}±{sd['Extreme-Hit']:.3f} | "
            f"Seg={m['ACCR-Seg']:.3f}±{sd['ACCR-Seg']:.3f} | Amp={m['Amp-MAE']:.3f}±{sd['Amp-MAE']:.3f}",
            flush=True,
        )
        OUT_SYN_T2S.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved ->", OUT_SYN_T2S, flush=True)


def run_real_all(device: torch.device) -> None:
    ds_configs = [
        {
            "name": "Traffic",
            "data_dir": ROOT / "data/traffic-18k",
            "qcache_tr": "qwen_cache/train.pt",
            "qcache_te": "qwen_cache/test.pt",
            "is_precip": False, "is_bipolar": False, "clip_zero": False,
            "v_host": ROOT / "outputs/traffic18k_verbalts_host/best.pt",
            "t_dir": ROOT / "outputs/t2s_real/traffic_18k",
            "t_cfg": {"cfg_scale": 1.5, "t_on": 12, "clip_zero": True},
        },
        {
            "name": "Precipitation",
            "data_dir": ROOT / "data/trace-precip",
            "qcache_tr": "qwen_cache_pure/train6k.pt",
            "qcache_te": "qwen_cache_pure/test1k.pt",
            "is_precip": True, "is_bipolar": False, "clip_zero": True,
            "v_host": ROOT / "outputs/trace_verbalts_host/best.pt",
            "t_dir": ROOT / "outputs/t2s_real/precipitation_16k",
            "t_cfg": {"cfg_scale": 1.0, "t_on": 30, "clip_zero": True},
        },
        {
            "name": "HH-Power",
            "data_dir": ROOT / "data/hh-power-16k",
            "qcache_tr": "qwen_cache/train.pt",
            "qcache_te": "qwen_cache/test.pt",
            "is_precip": False, "is_bipolar": False, "clip_zero": False,
            "v_host": ROOT / "outputs/hh_power_verbalts_host/best.pt",
            "t_dir": ROOT / "outputs/t2s_real/hh_power_16k",
            "t_cfg": {"cfg_scale": 1.0, "t_on": 12, "clip_zero": True},
        },
        {
            "name": "Grid-Freq",
            "data_dir": ROOT / "data/grid-freq-16k",
            "qcache_tr": "qwen_cache/train.pt",
            "qcache_te": "qwen_cache/test.pt",
            "is_precip": False, "is_bipolar": True, "clip_zero": False,
            "v_host": ROOT / "outputs/gridfreq16k_verbalts_host/best.pt",
            "t_dir": ROOT / "outputs/t2s_real/grid_freq_16k",
            "t_cfg": {"cfg_scale": 1.0, "t_on": 12, "clip_zero": False},
        },
    ]

    all_res = json.loads(OUT_REAL.read_text(encoding="utf-8")) if OUT_REAL.is_file() else {}
    for cfg in ds_configs:
        name = cfg["name"]
        if name in all_res:
            print(f"\n=== {name} (cached, skipping) ===", flush=True)
            continue
        ddir = cfg["data_dir"]
        print(f"\n================ {name} Vanilla TD-Conv (VerbalTS + T2S, 3 seeds) ================", flush=True)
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
                return {m: float(r[m]) for m in REAL_METRICS}
            return eval_nonneg(arr, te_meta, te_gt, _ets, attr, mu_j, cov_j, te_txt, mu, sd, thr, do_clip, device)

        tr_flat = tr_x[:, :, 0]
        n_tr = len(qf_tr)
        tr_flat_q = tr_flat[:n_tr]
        tr_caps_q = tr_caps[:n_tr]
        ds_out = {}

        # 1. VerbalTS + Vanilla TD-Conv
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
        vplug = train_vanilla_tdconv(vx0, vt, vidx, tr_flat_q, qf_tr, qm_tr, device, epochs=15, tag=f"{name}-VerbalTS")
        v_seeds = []
        for s in SEEDS:
            arr = sample_verbalts_vanilla_real(vhost, vplug, qf_te, qm_te, device, is_qwen, None if is_qwen else te_caps, v_vocab, seed=s)
            v_seeds.append(eval_arr_ds(arr, cfg["clip_zero"]))
        ds_out["VerbalTS"] = summarize(v_seeds)
        vm, vs = ds_out["VerbalTS"]["mean"], ds_out["VerbalTS"]["std"]
        print(f"  [VerbalTS + TD-Conv] CTTP={vm['CTTP']:.2f}±{vs['CTTP']:.2f} | J={vm['J-FTSD']:.3f}±{vs['J-FTSD']:.3f} | ACCR={vm['ACCR-All']:.4f}±{vs['ACCR-All']:.4f} | Ext={vm['Ext-Hit']:.3f}±{vs['Ext-Hit']:.3f} | Seg={vm['Seg-Acc']:.3f}±{vs['Seg-Acc']:.3f} | Amp={vm['Amp-MAE']:.4f}±{vs['Amp-MAE']:.4f}", flush=True)

        # 2. T2S + Vanilla TD-Conv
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
        tplug = train_vanilla_tdconv(tx0, tt, tidx, tr_flat_q, qf_tr, qm_tr, device, epochs=15, tag=f"{name}-T2S")
        t_seeds = []
        for s in SEEDS:
            arr = sample_t2s_vanilla(thost, ae, tplug, emb_te, qf_te, qm_te, steps, tc["cfg_scale"], device, seed=s)
            t_seeds.append(eval_arr_ds(arr, tc["clip_zero"]))
        ds_out["T2S"] = summarize(t_seeds)
        tm, ts = ds_out["T2S"]["mean"], ds_out["T2S"]["std"]
        print(f"  [T2S      + TD-Conv] CTTP={tm['CTTP']:.2f}±{ts['CTTP']:.2f} | J={tm['J-FTSD']:.3f}±{ts['J-FTSD']:.3f} | ACCR={tm['ACCR-All']:.4f}±{ts['ACCR-All']:.4f} | Ext={tm['Ext-Hit']:.3f}±{ts['Ext-Hit']:.3f} | Seg={tm['Seg-Acc']:.3f}±{ts['Seg-Acc']:.3f} | Amp={tm['Amp-MAE']:.4f}±{ts['Amp-MAE']:.4f}", flush=True)

        all_res[name] = ds_out
        OUT_REAL.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print("\nSaved ->", OUT_REAL, flush=True)


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    run_synthex_t2s(device)
    run_real_all(device)


if __name__ == "__main__":
    main()
