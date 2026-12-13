"""SIST-style validation-set hyperparameter search for V3.1 (smooth_out) on VerbalTS-Qwen3 (Synth-EX).

Protocol (aligned with SIST_验证集搜参方法.md):
  - Fixed lock_mode='smooth_out' (no t_lock tuning).
  - Search inference-time knobs (t_ca, tau_sbd) on val (512 samples, seed=42) with paired noise.
  - Select champion by Joint (ACCR-All + CTTP) criterion.
  - Verify champion on test_id and test_extreme without further tuning.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
VERBAL = Path(os.environ.get("VERBALTS_DIR", r"D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS"))
sys.path.insert(0, str(VERBAL))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
from plugin import ExtremeAffinePlugin, SpectralScheduler, parse_batch_intents  # noqa: E402
from train_verbalts_qwen_host import SynthEXVerbalTSQwen  # noqa: E402

DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"
HOST_CKPT = ROOT / "outputs" / "verbalts_qwen_host" / "best.pt"
KERNEL_NPZ = ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz"
PLUGIN_PT = ROOT / "outputs" / "verbalts_qwen_plus_v31_kshape" / "plugin.pt"
OUT_DIR = ROOT / "outputs" / "verbalts_qwen_plus_v31_kshape" / "val_search"


@torch.no_grad()
def sample_smooth_out(
    host: SynthEXVerbalTSQwen,
    plugin: ExtremeAffinePlugin,
    caps: list[str],
    q_feats: torch.Tensor,
    q_masks: torch.Tensor,
    t_ca: int,
    tau_sbd: float,
    device: torch.device,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    ddim = host.generator.ddim
    tp_single = torch.arange(128, dtype=torch.float32, device=device)

    gens = []
    for i in range(0, len(caps), 128):
        qf = q_feats[i : i + 128].to(device)
        qm = q_masks[i : i + 128].to(device)
        batch_caps = caps[i : i + 128]
        intent = parse_batch_intents(batch_caps, device)
        B = qf.shape[0]
        tp = tp_single.unsqueeze(0).expand(B, -1)
        tokens, pad = host.attr_en(qf, qm)

        x = torch.randn((B, 1, 128), device=device)
        x_bg = None
        m_time = (intent["frame_mask"].repeat_interleave(4, dim=1)[:, :128] * intent["g_txt"].view(B, 1)).clamp(0.0, 1.0)
        x0_prev = None
        scheduler = SpectralScheduler(tau_sbd=tau_sbd, tau_see=1.50, t_max_gate=t_ca, t_min_always=4)

        for step in range(host.generator.num_steps - 1, -1, -1):
            noise = torch.randn_like(x)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            attr_emb = host.cond_projector(tokens, t, pad)
            pred_noise, _ = host.generator.predict_noise(x, tp, attr_emb, t)
            x0_hat = ddim.predict_x0(x, pred_noise, t)[:, 0, :]
            g_time, _ = scheduler.step(x0_hat, step, intent["frame_mask"])

            if step <= t_ca:
                if x_bg is None:
                    x_bg = x.clone()
                pred_noise_bg, _ = host.generator.predict_noise(x_bg, tp, attr_emb, t)
                x0_bg = ddim.predict_x0(x_bg, pred_noise_bg, t)[:, 0, :]
                x_bg = ddim.reverse(x_bg, pred_noise_bg, t, noise, is_determin=True)
            else:
                x0_bg = x0_hat

            if step <= t_ca and float(g_time.max()) > 0.0:
                out = plugin(x0_hat, t, qf, qm, intent, g_time=g_time)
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(HOST_CKPT, map_location=device, weights_only=False)
    host = SynthEXVerbalTSQwen(ckpt["diff_cfg"], ckpt["cond_cfg"], qwen_dim=ckpt["qwen_dim"])
    host.load_state_dict(ckpt["model"]); host.eval()

    knpz = np.load(KERNEL_NPZ)
    pckpt = torch.load(PLUGIN_PT, map_location=device, weights_only=False)
    plugin = ExtremeAffinePlugin(
        vocab_size=10,
        kernels_real=knpz["kernels_real"],
        kernels_imag=knpz["kernels_imag"],
        bin_std=pckpt["bin_std"],
        d_model=64,
        n_steps=50,
        txt_in_dim=ckpt["qwen_dim"],
        kernel_pol=knpz["polarity"] if "polarity" in knpz else None,
    ).to(device)
    plugin.load_state_dict(pckpt["plugin"]); plugin.eval()

    # Fixed 512-sample val subset (SIST protocol: seed=2026 permutation, sampling seed=42)
    val_caps_all = [str(c) for c in np.load(DATA / "val_text_caps.npy", allow_pickle=True)]
    val_meta_all = dict(np.load(DATA / "val_meta_gt.npz"))
    q_val = torch.load(QWEN_CACHE / "val.pt", map_location="cpu", weights_only=False)

    idx = np.random.default_rng(2026).permutation(len(val_caps_all))[:512]
    val_caps = [val_caps_all[i] for i in idx]
    val_meta = {k: v[idx] for k, v in val_meta_all.items()}
    qf_val, qm_val = q_val["feats"][idx], q_val["masks"][idx]

    grid = [(t_ca, tau_sbd) for t_ca in (12, 16, 20, 24) for tau_sbd in (0.04, 0.08, 0.14)]
    val_results = []
    for t_ca, tau_sbd in grid:
        gen = sample_smooth_out(host, plugin, val_caps, qf_val, qm_val, t_ca, tau_sbd, device, seed=42)
        dist = eval_cttp_and_jftsd(gen, val_caps, device)
        accr = eval_accr(gen, val_meta, device)
        joint = 0.5 * accr["ACCR-All"] + 0.5 * (dist["CTTP"] / 100.0)
        row = {"t_ca": t_ca, "tau_sbd": tau_sbd, "joint_score": joint, **dist, **accr}
        val_results.append(row)
        print(f"[val] t_ca={t_ca:2d} tau_sbd={tau_sbd:.2f} | CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} joint={joint:.4f}", flush=True)

    # Select champion by joint_score
    champ = max(val_results, key=lambda r: r["joint_score"])
    print(f"\n[CHAMPION] t_ca={champ['t_ca']}, tau_sbd={champ['tau_sbd']} (joint={champ['joint_score']:.4f})", flush=True)

    # Verify champion on test_id and test_extreme
    test_verify = {}
    for sp in ("test_id", "test_extreme"):
        caps = [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)]
        meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
        q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
        gen = sample_smooth_out(host, plugin, caps, q_sp["feats"], q_sp["masks"], champ["t_ca"], champ["tau_sbd"], device, seed=0)
        dist = eval_cttp_and_jftsd(gen, caps, device)
        accr = eval_accr(gen, meta, device)
        test_verify[sp] = {**dist, **accr}
        print(f"[TEST][{sp}] CTTP={dist['CTTP']:.2f} J-FTSD={dist['J-FTSD']:.3f} ACCR-All={accr['ACCR-All']:.4f} Ext-Hit={accr['Extreme-Hit']:.4f} Sub-Comp={accr['Sub-Compliance']:.4f}", flush=True)

    (OUT_DIR / "val_search_results.json").write_text(
        json.dumps({"val_grid": val_results, "champion": champ, "test_verify": test_verify}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
