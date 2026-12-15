"""Zero-retrain test of pulse low-frequency envelope restoration on Synth-EX (VerbalTS-Qwen3, test_extreme).

Compares 4 modes on exact same seed=0:
  - baseline     : strict hard-frozen f <= 1 (Y_full[:2] = S_bg[:2])
  - lp_env_0.5   : adds 0.5 * STFT(unipolar_delta)[:2] back to S_bg[:2]
  - lp_env_1.0   : adds 1.0 * STFT(unipolar_delta)[:2] back to S_bg[:2]
  - mainlobe_1.0 : replaces delta = istft(Y_full) - x0_bg with polarity-consistent main-lobe only

Also plots a 2x2 visual comparison including Case #828 and saves metrics + figure.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(ROOT / "src"),
    str(ROOT / "scripts" / "train"),
    str(ROOT / "scripts" / "eval"),
    str(ROOT / "scripts" / "archive"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from eval_synthex import eval_accr, eval_cttp_and_jftsd
from eval_tcep_bench import acf_vec
from eval_transport_cttp_accr import frechet_distance, stats
from plugin.stft_utils import istft_1d, make_hann, stft_1d, zero_edge_imag
from run_synthex_unified_both import eval_arr, fmt
from train_lsih_kernel_fix import KernelFixLSIHPlugin
from train_plugin import compute_bin_std
from train_plugin_qwen_host import SynthEXVerbalTSQwen

OUT = ROOT / "outputs" / "pulse_env_comp"
ART_DIR = Path(r"C:\Users\Chuya\.gemini\antigravity\brain\e572fcef-55ca-4981-a935-bd0f49e4c51a")
DATA = ROOT / "data" / "synth-ex"
QWEN_CACHE = DATA / "qwen_cache"


def apply_env_comp(
    S_bg: torch.Tensor,
    Y_ev: torch.Tensor,
    x0_bg: torch.Tensor,
    win: torch.Tensor,
    env_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (x0_tilde, Y_ev_out) with optional pulse-only low-frequency envelope compensation."""
    Y_full_hp = torch.complex(
        torch.cat([S_bg[:, :2, :].real, Y_ev.real], dim=1),
        zero_edge_imag(torch.cat([S_bg[:, :2, :].imag, Y_ev.imag], dim=1)),
    )
    x0_hp = istft_1d(Y_full_hp, win)
    if env_mode == "baseline":
        return x0_hp, Y_ev

    delta = x0_hp - x0_bg  # (B, 128) zero-mean high-pass pulse delta
    # Dominant polarity per sequence from the peak-magnitude excursion
    idx_pk = delta.abs().argmax(dim=1, keepdim=True)
    pk_val = delta.gather(1, idx_pk)
    sgn = torch.where(pk_val >= 0, torch.ones_like(pk_val), -torch.ones_like(pk_val))
    # Unipolar same-polarity pulse (cancels opposite-polarity Mexican-hat sidelobes)
    u = sgn * torch.clamp(sgn * delta, min=0.0)

    if env_mode in ("lp_env_0.5", "lp_env_1.0"):
        alpha = 0.5 if env_mode == "lp_env_0.5" else 1.0
        # Restore ONLY the missing low-freq (f <= 1) STFT support of the pulse itself
        U_stft = stft_1d(u, win)
        D_stft = stft_1d(delta, win)
        lp_fix = alpha * (U_stft[:, :2, :] - D_stft[:, :2, :])
        S_lf = S_bg[:, :2, :] + lp_fix
        Y_comp = torch.complex(
            torch.cat([S_lf.real, Y_ev.real], dim=1),
            zero_edge_imag(torch.cat([S_lf.imag, Y_ev.imag], dim=1)),
        )
        return istft_1d(Y_comp, win), Y_ev
    elif env_mode == "mainlobe_1.0":
        return x0_bg + u, Y_ev
    else:
        raise ValueError(f"Unknown env_mode: {env_mode}")


@torch.no_grad()
def sample_env_comp(
    host: SynthEXVerbalTSQwen,
    plugin: KernelFixLSIHPlugin,
    qf_all: torch.Tensor,
    qm_all: torch.Tensor,
    device: torch.device,
    env_mode: str,
    t_ca: int = 20,
    t_ext: int = 4,
    t_sub: int = 1,
    tau_ext: float = 0.35,
    seed: int = 0,
) -> np.ndarray:
    torch.manual_seed(seed)
    host.eval()
    plugin.eval()
    plugin.gain_mode = "thresh"
    plugin.tau_ext = tau_ext
    plugin.tau_sub = tau_ext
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
        x_bg = None
        E_prev = None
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
                ip = out["intent_pred"]
                smasks = ip["seg_frame_masks"]
                rp = ip["regime_probs"]
                is_ext_seg = (rp[:, :, 2] >= tau_ext).float() * ip["active_prob"]
                is_sub_seg = ((rp[:, :, 1] >= tau_ext) & (rp[:, :, 2] < tau_ext)).float() * ip["active_prob"]
                ext_f = torch.einsum("bs,sf->bf", is_ext_seg, smasks).clamp(0.0, 1.0)
                sub_f = torch.einsum("bs,sf->bf", is_sub_seg, smasks).clamp(0.0, 1.0)
                g_b = ip["g_txt_prob"].view(B, 1)
                lock_mask = torch.maximum(
                    (ext_f >= 0.3).float() * float(step <= t_ext),
                    (sub_f >= 0.3).float() * float(step <= t_sub),
                ).unsqueeze(1)
                M_spec = (ip["frame_mask"] * g_b).clamp(0.0, 1.0).unsqueeze(1)
                S_bg = stft_1d(x0_bg, win)
                E_cur = out["Y_ev"]
                E_ev = E_cur if E_prev is None else (lock_mask * E_prev + (1.0 - lock_mask) * E_cur)
                Y_ev = M_spec * E_ev + (1.0 - M_spec) * S_bg[:, 2:, :]
                x0_tilde, E_prev = apply_env_comp(S_bg, Y_ev, x0_bg, win, env_mode)
                if step == 0:
                    x = x0_tilde.unsqueeze(1)
                    continue
                ab_s = ddim.alpha_bar_sqrt[t].view(B, 1, 1)
                omab_s = ddim.one_minus_alpha_bar_sqrt[t].view(B, 1, 1).clamp_min(1e-6)
                eff_noise = (x - ab_s * x0_tilde.unsqueeze(1)) / omab_s
                x = ddim.reverse(x, eff_noise, t, noise, is_determin=False)
            else:
                x = ddim.reverse(x, pred_noise, t, noise, is_determin=False)
        gens.append(x[:, 0, :].cpu().numpy())
    return np.concatenate(gens, axis=0).astype(np.float32)


def _first_event(meta: dict, i: int) -> tuple[int, int, float]:
    ev_ts = meta["ev_ts"]
    ev_te = meta["ev_te"]
    ts_row = np.atleast_1d(ev_ts[i])
    te_row = np.atleast_1d(ev_te[i])
    pol = meta.get("ev_pol", meta.get("ev_polarity", None))
    for k in range(len(ts_row)):
        if int(te_row[k]) > int(ts_row[k]):
            p = float(np.atleast_1d(pol[i])[k]) if pol is not None else 0.0
            return int(ts_row[k]), int(te_row[k]), p
    return -1, -1, 0.0


def measure_sidelobe(arr: np.ndarray, v0_arr: np.ndarray, meta: dict) -> float:
    """Mean max opposite-polarity excursion relative to V0 inside a +/-18-step halo around the GT event."""
    vals = []
    for i in range(len(arr)):
        ts, te, p = _first_event(meta, i)
        if te <= ts:
            continue
        d = arr[i] - v0_arr[i]
        lo, hi = max(0, ts - 18), min(128, te + 18)
        seg = d[lo:hi]
        s = float(np.sign(p)) if p != 0 else (1.0 if seg[np.argmax(np.abs(seg))] >= 0 else -1.0)
        vals.append(float(np.maximum(-s * seg, 0.0).max()))
    return float(np.mean(vals)) if vals else 0.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    knpz = np.load(ROOT / "outputs" / "spectral_kernels" / "unit_kernels_15x9.npz")
    tr_meta = dict(np.load(DATA / "train_meta_gt.npz"))
    bin_std = compute_bin_std(tr_meta["r_gt"], device)

    vckpt = torch.load(ROOT / "outputs" / "verbalts_qwen_host" / "best.pt", map_location=device, weights_only=False)
    vhost = SynthEXVerbalTSQwen(vckpt["diff_cfg"], vckpt["cond_cfg"], qwen_dim=vckpt["qwen_dim"])
    vhost.load_state_dict(vckpt["model"])
    vhost.eval()

    vplug = KernelFixLSIHPlugin(
        kernels_real=knpz["kernels_real"], kernels_imag=knpz["kernels_imag"], kernel_pol=knpz["polarity"],
        kernel_topo=knpz["topo"], bin_std=bin_std, txt_in_dim=1024, d_model=64, n_steps=50, mode="segment", n_segments=3,
    ).to(device)
    vplug.load_state_dict(torch.load(ROOT / "outputs" / "lsih_kernel_fix" / "lsih_kfix.pt", map_location=device, weights_only=False))

    sp = "test_extreme"
    q_sp = torch.load(QWEN_CACHE / f"{sp}.pt", map_location="cpu", weights_only=False)
    gt_x = np.load(DATA / f"{sp}_ts.npy").astype(np.float32)[:, :, 0]
    te_meta = dict(np.load(DATA / f"{sp}_meta_gt.npz"))
    v0_arr = np.load(ROOT / "outputs" / "verbalts_qwen_host" / f"gen_{sp}.npy").astype(np.float32)

    r_v0 = eval_arr(v0_arr, sp, device)
    print(f"=== Synth-EX [{sp}] Pulse Envelope Compensation (seed=0) ===", flush=True)
    print(fmt("V0", r_v0), flush=True)

    results = {"V0": r_v0}
    arrays = {"V0": v0_arr}
    for mode in ("baseline", "lp_env_0.5", "lp_env_1.0", "mainlobe_1.0"):
        arr = sample_env_comp(vhost, vplug, q_sp["feats"], q_sp["masks"], device, env_mode=mode, seed=0)
        r = eval_arr(arr, sp, device)
        sl = measure_sidelobe(arr, v0_arr, te_meta)
        r["Sidelobe-Opp"] = sl
        results[mode] = r
        arrays[mode] = arr
        print(fmt(mode, r, r_v0) + f" | SidelobeOpp={sl:.3f}", flush=True)

    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Visual comparison: Case #828 + 3 diverse extreme cases with clear sidelobes in baseline
    opp_scores = []
    for i in range(len(gt_x)):
        ts, te, p = _first_event(te_meta, i)
        if te <= ts:
            opp_scores.append(-1.0)
            continue
        d = arrays["baseline"][i] - v0_arr[i]
        lo, hi = max(0, ts - 18), min(128, te + 18)
        seg = d[lo:hi]
        s = float(np.sign(p)) if p != 0 else (1.0 if seg[np.argmax(np.abs(seg))] >= 0 else -1.0)
        opp_scores.append(float(np.maximum(-s * seg, 0.0).max()))
    opp_scores = np.array(opp_scores)

    # Pick Case #828 first, then pick 3 distinct topologies with largest baseline sidelobe reduction
    chosen = [828]
    raw_topo = te_meta.get("ev_topo", None)
    topo_arr = np.array([int(np.atleast_1d(raw_topo[i])[0]) if raw_topo is not None else 0 for i in range(len(gt_x))], dtype=np.int64)
    for t_id in (2, 3, 4, 1):
        if len(chosen) >= 4:
            break
        idxs = [int(i) for i in np.argsort(-opp_scores) if topo_arr[i] == t_id and i not in chosen]
        if idxs:
            chosen.append(idxs[0])
    while len(chosen) < 4:
        for i in np.argsort(-opp_scores):
            if int(i) not in chosen:
                chosen.append(int(i))
                break

    topo_names = {1: "Sharp Impulse", 2: "Skewed Surge", 3: "Double Peaks", 4: "Slow-Fall Drop"}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)
    t_axis = np.arange(128)
    for ax, idx in zip(axes.flat, chosen):
        tid = int(topo_arr[idx])
        ax.plot(t_axis, gt_x[idx], color="#1e293b", lw=2.0, label="GT (Synth-EX)")
        ax.plot(t_axis, v0_arr[idx], color="#64748b", lw=1.3, ls="--", alpha=0.85, label="VerbalTS (V0)")
        ax.plot(t_axis, arrays["baseline"][idx], color="#dc2626", lw=1.6, alpha=0.88, label="Baseline (hard f≤1)")
        ax.plot(t_axis, arrays["lp_env_1.0"][idx], color="#2563eb", lw=1.8, alpha=0.92, label="LP-Env (f≤1 pulse)")
        ax.plot(t_axis, arrays["mainlobe_1.0"][idx], color="#059669", lw=1.9, alpha=0.95, label="MainLobe (unipolar)")
        ax.set_title(f"{topo_names.get(tid, 'Event')} (Case #{idx})", fontsize=11, fontweight="bold")
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("Time Step", fontsize=9)
        ax.set_ylabel("Value", fontsize=9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("Pulse Low-Frequency Envelope Restoration vs. Hard-Frozen f≤1 (VerbalTS-Qwen3, Synth-EX test_extreme)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    fig_path = OUT / "comparison_cases.png"
    art_path = ART_DIR / "pulse_env_comp_cases.png"
    fig.savefig(fig_path, bbox_inches="tight")
    fig.savefig(art_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {fig_path}\nSaved artifact -> {art_path}", flush=True)


if __name__ == "__main__":
    main()
