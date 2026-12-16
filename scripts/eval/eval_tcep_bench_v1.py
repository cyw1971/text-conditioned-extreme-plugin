"""TCEP-Bench v1.0: Three-Axis Benchmark Evaluator + Synth-EX Diagnostic Suite.

Axes (universal across datasets):
  Axis I   - Intrinsic Preservation : LF-Drift (paired), Bg-Drift (paired), ACF-MAE, FID
  Axis II  - Extrinsic Fidelity     : Ext-Hit, Sub-Comp, Delta-Sev, Seg-Acc, Amp-MAE
  Axis III - Joint Alignment        : CTTP, J-FTSD, ACCR-All

Synth-EX Diagnostic Suite (metadata-grounded):
  - Topo-Macro-F1 (+ per-topology recall: sharp, skewed, double, slow_fall)
  - Polarity-Acc (peak +1 vs trough -1 inside event window)
  - Asymmetry-Acc (skewed_surge fast-rise vs slow_fall_drop slow-rise slope mirror)
  - Counterfactual Consistency on test_cf: CF-Mono (strict ordering), CF-Bg-Var (background stability)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_synthex import eval_accr, eval_cttp_and_jftsd  # noqa: E402
def acf_vec(x: np.ndarray, max_lag: int = 12) -> np.ndarray:
    xc = x - x.mean(axis=1, keepdims=True)
    var = np.sum(xc ** 2, axis=1) + 1e-8
    return np.array([np.mean(np.sum(xc[:, :-lag] * xc[:, lag:], axis=1) / var) for lag in range(1, max_lag + 1)])
from plugin.stft_utils import make_hann, stft_1d  # noqa: E402
from synthex.eval_models import SynthEXAttributeEvaluator  # noqa: E402
from synthex.generator import (  # noqa: E402
    REGIME_EXT,
    REGIME_SUB,
    SEGMENTS,
    THETA_EXT,
    TOPO_DOUBLE,
    TOPO_SHARP,
    TOPO_SKEWED,
    TOPO_SLOW_FALL,
)

DATA = ROOT / "data" / "synth-ex"
OUT = ROOT / "outputs" / "tcep_bench_v1"
CKPT_DIR = ROOT / "checkpoints" / "evaluators"
SPLITS = ("test_id", "test_extreme", "test_morph_sub", "test_cf")


def build_time_mask_np(meta: dict) -> np.ndarray:
    n = meta["ev_valid"].shape[0]
    m = np.zeros((n, 128), dtype=np.float32)
    for i in range(n):
        for j in range(meta["ev_valid"].shape[1]):
            if meta["ev_valid"][i, j]:
                ts = max(0, int(meta["ev_ts"][i, j]))
                te = min(127, int(meta["ev_te"][i, j]))
                m[i, ts : te + 1] = 1.0
    return m


def compute_paired_drifts(arr: np.ndarray, v0: np.ndarray, m_time: np.ndarray, device: torch.device) -> tuple[float, float]:
    win = make_hann(device)
    with torch.no_grad():
        xa = torch.from_numpy(arr.astype(np.float32)).to(device)
        x0 = torch.from_numpy(v0.astype(np.float32)).to(device)
        Sa = stft_1d(xa, win)[:, :2, :]
        S0 = stft_1d(x0, win)[:, :2, :]
        lf_drift = float(((Sa.real - S0.real) ** 2 + (Sa.imag - S0.imag) ** 2).mean().item())
    bg_m = 1.0 - m_time
    bg_drift = float((((arr - v0) ** 2) * bg_m).sum() / max(float(bg_m.sum()), 1.0))
    return lf_drift, bg_drift


def compute_extrinsic_physics(arr: np.ndarray, gt: np.ndarray, meta: dict) -> dict:
    b_gt = meta["b_gt"].astype(np.float32)
    res_gen = arr - b_gt
    res_gt = gt - b_gt
    ext_peaks_gen, sub_peaks_gen = [], []
    amp_errs = []
    for i in range(len(arr)):
        for j in range(meta["ev_valid"].shape[1]):
            if not meta["ev_valid"][i, j]:
                continue
            ts = max(0, int(meta["ev_ts"][i, j]))
            te = min(127, int(meta["ev_te"][i, j]))
            pk_g = float(np.max(np.abs(res_gen[i, ts : te + 1])))
            pk_r = float(np.max(np.abs(res_gt[i, ts : te + 1])))
            amp_errs.append(abs(pk_g - pk_r))
            reg = int(meta["ev_regime"][i, j])
            if reg == REGIME_EXT:
                ext_peaks_gen.append(pk_g)
            elif reg == REGIME_SUB:
                sub_peaks_gen.append(pk_g)
    ext_hit = float(np.mean(np.array(ext_peaks_gen) >= THETA_EXT)) if ext_peaks_gen else float("nan")
    sub_comp = float(np.mean(np.array(sub_peaks_gen) < THETA_EXT)) if sub_peaks_gen else float("nan")
    delta_sev = float(np.mean(ext_peaks_gen) - np.mean(sub_peaks_gen)) if (ext_peaks_gen and sub_peaks_gen) else float("nan")
    amp_mae = float(np.mean(amp_errs)) if amp_errs else float("nan")
    return {"Ext-Hit": ext_hit, "Sub-Comp": sub_comp, "Delta-Sev": delta_sev, "Amp-MAE": amp_mae}


def compute_diagnostics(arr: np.ndarray, meta: dict, attr_eval: SynthEXAttributeEvaluator, device: torch.device) -> dict:
    # 1. Per-topology recall & Macro-F1 from frozen attribute evaluator (classes 1..8 -> 4 topologies)
    with torch.no_grad():
        preds = []
        for i in range(0, len(arr), 256):
            xb = torch.from_numpy(arr[i : i + 256].astype(np.float32)).to(device)
            out = attr_eval(xb)
            preds.append(out["seg_topo_logits"].argmax(dim=-1).cpu().numpy())
    seg_topo_pred = np.concatenate(preds, axis=0)  # (N, 3)

    # Collapse (topo, polarity) -> topo id in {0,1,2,3,4}
    def to_topo4(c: np.ndarray) -> np.ndarray:
        out = np.zeros_like(c)
        out[(c == 1) | (c == 2)] = TOPO_SHARP
        out[(c == 3) | (c == 4)] = TOPO_SKEWED
        out[(c == 5) | (c == 6)] = TOPO_DOUBLE
        out[(c == 7) | (c == 8)] = TOPO_SLOW_FALL
        return out

    gt_t4 = np.zeros((len(arr), 3), dtype=np.int64)
    for i in range(len(arr)):
        for j in range(meta["ev_valid"].shape[1]):
            if meta["ev_valid"][i, j]:
                s = int(meta["ev_segment"][i, j])
                gt_t4[i, s] = int(meta["ev_topology"][i, j])
    pr_t4 = to_topo4(seg_topo_pred)

    f1s = []
    recalls = {}
    for tid, name in [(TOPO_SHARP, "sharp"), (TOPO_SKEWED, "skewed"), (TOPO_DOUBLE, "double"), (TOPO_SLOW_FALL, "slow_fall")]:
        g = gt_t4 == tid
        p = pr_t4 == tid
        tp = float((g & p).sum())
        fp = float((~g & p).sum())
        fn = float((g & ~p).sum())
        rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls[name] = rec
        if (tp + fn) > 0:
            f1s.append(f1)
    topo_macro_f1 = float(np.mean(f1s)) if f1s else float("nan")

    # 2. Polarity-Acc & Asymmetry-Acc (skewed_surge vs slow_fall_drop slope mirror)
    b_gt = meta["b_gt"].astype(np.float32)
    res = arr - b_gt
    pol_ok, pol_tot = 0, 0
    asym_ok, asym_tot = 0, 0
    for i in range(len(arr)):
        for j in range(meta["ev_valid"].shape[1]):
            if not meta["ev_valid"][i, j]:
                continue
            ts = max(0, int(meta["ev_ts"][i, j]))
            te = min(127, int(meta["ev_te"][i, j]))
            win_r = res[i, ts : te + 1]
            if win_r.size < 3:
                continue
            pol_gt = int(meta["ev_polarity"][i, j])
            idx_pk = int(np.argmax(np.abs(win_r)))
            val_pk = float(win_r[idx_pk])
            pol_ok += int((val_pk >= 0 and pol_gt == 1) or (val_pk < 0 and pol_gt == -1))
            pol_tot += 1

            topo_gt = int(meta["ev_topology"][i, j])
            if topo_gt in (TOPO_SKEWED, TOPO_SLOW_FALL):
                # Align sign so positive peak goes up; compare left rise slope vs right fall slope around peak
                w_signed = win_r * float(pol_gt)
                t_pk = ts + int(np.argmax(w_signed))
                l0, r1 = max(0, t_pk - 10), min(127, t_pk + 10)
                if t_pk > l0 and r1 > t_pk:
                    rise_slope = float(np.max(np.diff(res[i, l0 : t_pk + 1] * pol_gt)))
                    fall_slope = float(np.max(-np.diff(res[i, t_pk : r1 + 1] * pol_gt)))
                    # skewed_surge: fast rise > fall; slow_fall_drop: fast fall > rise
                    ok = (rise_slope > fall_slope) if topo_gt == TOPO_SKEWED else (fall_slope > rise_slope)
                    asym_ok += int(ok)
                    asym_tot += 1

    return {
        "Topo-Macro-F1": topo_macro_f1,
        "Topo-Recall": recalls,
        "Polarity-Acc": float(pol_ok / max(pol_tot, 1)),
        "Asymmetry-Acc": float(asym_ok / max(asym_tot, 1)) if asym_tot > 0 else float("nan"),
    }


def compute_cf_metrics(arr: np.ndarray, meta: dict) -> dict:
    # test_cf has 250 quads: cf[0]=none, cf[1]=sub_single, cf[2]=sub_double, cf[3]=ext_double
    # Target segment is randomized across seg in {0, 1, 2}; read actual [ev_ts, ev_te] from meta.
    n_q = len(arr) // 4
    T = arr.shape[1]
    b_gt = meta["b_gt"].astype(np.float32)
    res = np.abs(arr - b_gt)
    ev_valid = meta["ev_valid"]
    ev_ts = meta["ev_ts"]
    ev_te = meta["ev_te"]
    mono_ext_gt_sub = 0
    mono_ev_gt_none = 0
    bg_vars = []
    for q in range(n_q):
        sl = slice(4 * q, 4 * q + 4)
        # Union of actual event windows across the quad (cf[1..3])
        ts_list, te_list = [], []
        for idx in range(4 * q, 4 * q + 4):
            for j in range(ev_valid.shape[1]):
                if ev_valid[idx, j]:
                    ts_list.append(int(ev_ts[idx, j]))
                    te_list.append(int(ev_te[idx, j]))
        if ts_list:
            ev_s = max(0, min(ts_list))
            ev_e = min(T, max(te_list) + 1)
        else:
            ev_s, ev_e = SEGMENTS[2]
        p_ev = res[sl, ev_s:ev_e].max(axis=1)  # (4,)
        if p_ev[3] > max(p_ev[1], p_ev[2]):
            mono_ext_gt_sub += 1
        if min(p_ev[1], p_ev[2], p_ev[3]) > p_ev[0]:
            mono_ev_gt_none += 1
        # Background variance strictly outside the true event window
        bg_mask = np.ones(T, dtype=bool)
        bg_mask[ev_s:ev_e] = False
        if np.any(bg_mask):
            bg = arr[sl][:, bg_mask]
            bg_vars.append(float(np.mean(np.var(bg, axis=0))))
    return {
        "CF-Mono-Ext>Sub": float(mono_ext_gt_sub / max(n_q, 1)),
        "CF-Mono-Ev>None": float(mono_ev_gt_none / max(n_q, 1)),
        "CF-Bg-Var": float(np.mean(bg_vars)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    attr_eval = SynthEXAttributeEvaluator().to(device)
    attr_ckpt = torch.load(CKPT_DIR / "attr_eval_synthex.pt", map_location=device, weights_only=False)
    attr_eval.load_state_dict(attr_ckpt["model"] if isinstance(attr_ckpt, dict) and "model" in attr_ckpt else attr_ckpt)
    attr_eval.eval()

    gt_all = {sp: np.load(DATA / f"{sp}_ts.npy")[:, :, 0].astype(np.float32) for sp in SPLITS}
    caps_all = {sp: [str(c) for c in np.load(DATA / f"{sp}_text_caps.npy", allow_pickle=True)] for sp in SPLITS}
    meta_all = {sp: dict(np.load(DATA / f"{sp}_meta_gt.npz")) for sp in SPLITS}
    m_time_all = {sp: build_time_mask_np(meta_all[sp]) for sp in SPLITS}

    arms_spec = {
        "verbalts": {
            "V0": lambda sp: ROOT / f"outputs/verbalts_qwen_host/gen_{sp}.npy",
            "diff_lock_4_1": lambda sp: ROOT / f"outputs/synthex_unified_both/verbalts/gen_{sp}_diff_lock_4_1.npy",
            "diff_lock_4_0s": lambda sp: ROOT / f"outputs/synthex_unified_both/verbalts/gen_{sp}_diff_lock_4_0s.npy",
        },
        "t2s": {
            "V0": lambda sp: ROOT / f"outputs/t2s_qwen_host/gen_{sp}.npy",
            "kfix_2x_no_fb": lambda sp: ROOT / f"outputs/t2s_kfix_2x/gen_{sp}_no_fb.npy",
            "kfix_2x_fb_1.0": lambda sp: ROOT / f"outputs/t2s_kfix_2x/gen_{sp}_fb_1.0.npy",
        },
    }

    results: dict = {}
    for host_name, methods in arms_spec.items():
        results[host_name] = {}
        print(f"\n==================== {host_name.upper()} (TCEP-Bench v1.0) ====================", flush=True)
        for sp in SPLITS:
            results[host_name][sp] = {}
            v0_arr = np.load(methods["V0"](sp)).astype(np.float32)
            print(f"\n-- {host_name} [{sp}] --", flush=True)
            for m_name, p_fn in methods.items():
                arr = np.load(p_fn(sp)).astype(np.float32)
                lf_d, bg_d = compute_paired_drifts(arr, v0_arr, m_time_all[sp], device)
                acf_m = float(np.mean(np.abs(acf_vec(arr) - acf_vec(gt_all[sp]))))
                dist = eval_cttp_and_jftsd(arr, caps_all[sp], device)
                accr = eval_accr(arr, meta_all[sp], device)
                phys = compute_extrinsic_physics(arr, gt_all[sp], meta_all[sp])
                diag = compute_diagnostics(arr, meta_all[sp], attr_eval, device)
                rec = {
                    "axis1_intrinsic": {
                        "LF-Drift": lf_d,
                        "Bg-Drift": bg_d,
                        "ACF-MAE": acf_m,
                        "FID": dist["FID"],
                    },
                    "axis2_extrinsic": {
                        "Ext-Hit": phys["Ext-Hit"],
                        "Sub-Comp": phys["Sub-Comp"],
                        "Delta-Sev": phys["Delta-Sev"],
                        "Seg-Acc": accr["ACCR-Seg"],
                        "Amp-MAE": phys["Amp-MAE"],
                    },
                    "axis3_alignment": {
                        "CTTP": dist["CTTP"],
                        "J-FTSD": dist["J-FTSD"],
                        "ACCR-All": accr["ACCR-All"],
                    },
                    "diagnostics": diag,
                }
                if sp == "test_cf":
                    rec["diagnostics"]["CF"] = compute_cf_metrics(arr, meta_all[sp])
                results[host_name][sp][m_name] = rec
                a1, a2, a3 = rec["axis1_intrinsic"], rec["axis2_extrinsic"], rec["axis3_alignment"]
                print(
                    f"  [{m_name:15s}] "
                    f"I:(LF={a1['LF-Drift']:.3f} Bg={a1['Bg-Drift']:.3f} ACF={a1['ACF-MAE']:.4f} FID={a1['FID']:.3f}) | "
                    f"II:(Ext={a2['Ext-Hit']:.3f} Sub={a2['Sub-Comp']:.3f} dSev={a2['Delta-Sev']:+.2f} Seg={a2['Seg-Acc']:.3f} Amp={a2['Amp-MAE']:.3f}) | "
                    f"III:(CTTP={a3['CTTP']:.2f} J={a3['J-FTSD']:.3f} ACCR={a3['ACCR-All']:.4f}) | "
                    f"Diag:(F1={diag['Topo-Macro-F1']:.3f} Pol={diag['Polarity-Acc']:.3f} Asym={diag['Asymmetry-Acc']:.3f})",
                    flush=True,
                )
                if sp == "test_cf":
                    cf = rec["diagnostics"]["CF"]
                    print(f"    CF: Mono(Ext>Sub)={cf['CF-Mono-Ext>Sub']:.3f}  Mono(Ev>None)={cf['CF-Mono-Ev>None']:.3f}  Bg-Var={cf['CF-Bg-Var']:.4f}", flush=True)

    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
