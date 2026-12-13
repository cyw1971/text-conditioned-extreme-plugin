# Version Evolution (`V1 → V3.1 → V4/LSIH`)

This document tracks the technical evolution of our plug-and-play STFT extreme-event plugin (`Π_ψ`), from the initial fixed-window prototype (`V1`) to the current zero-regex, cross-paradigm architecture.

| Version | Core Change | Problem Addressed | Key Trade-off / Outcome |
| :--- | :--- | :--- | :--- |
| **`V1`** | Fixed activation window + soft frame addressing + Euclidean STFT K-Means kernels | First closed-loop proof of STFT residual intervention on frozen host | Validated concept; smeared peaks across frames due to soft addressing & fixed window |
| **`V2`** | Dynamic **SBD/SEE spectral scheduler** + **hard 1-hot frame stamping** at inference | Eliminated frame-smearing & unnecessary early-step interventions | Sharper morphology & better compliance; host still shaved peaks back in final steps |
| **`V3`** | Added **anti-pushback locking** (`t_lock`) in final denoising steps | Countered host's mean-smoothing inertia at low noise | Strongly increased peak retention; fixed `t_lock` could slightly overshoot sub-threshold events |
| **`V3.1`** | **Pretrained text adapter** (`Qwen3-Embedding-0.6B`, `1024→64`) + **dual-regime gain** + **non-event isolation** (`m_time` & `x0_bg`) | Replaced closed-vocab encoder; enabled strict background preservation & `Sub` vs `Extreme` calibration | Worked cleanly across both **Diffusion** (`VerbalTS`) and **Flow Matching** (`T2S`) hosts |
| **`V3.1 + k-Shape`** | Replaced Euclidean STFT K-Means with **shift-invariant time-domain `k-Shape (SBD) → STFT`** kernels (legacy kept via `--method stft_kmeans`) | Eliminated sub-frame complex phase cancellation during kernel averaging | `4.28×` peak retention under ±2-sample jitter; higher ISTFT-STFT energy retention (`0.794–0.926`) |
| **`V3.1 + smooth_out` / opt `t_lock`** | Added hyperparameter-free **output-side smooth trust handover** (`λ_t = 1 - ᾱ_t` or `1 - t_rf`); kept `t_lock` as optional `val`-tuned engineering switch | Prevented input-side compounding overshoot & boundary ACF degradation | `smooth_out` optimal for balanced fidelity (`VerbalTS`, real datasets); `t_lock=2` optimal on `T2S` (`test_id` all-metric win) |
| **`V3.1 + PosRefine`** | Added `+16`-param **host energy/low-freq curvature position prior** + explicit anchor cross-entropy loss (`l_pos`) | Refined in-segment peak placement using host intermediate context | Substantial gains in `CTTP`, `J-FTSD`, `FID`, `Double-Peak-Recall`, and `Sub-Comp` on both hosts |
| **`V4 / LSIH` *(in progress)*** | Replaced hard regex parser (`text_parser.py`) with **Learnable Semantic Intent Head** supporting configurable `n_segments` (`Seg3`/`Seg4`) and **continuous 33-frame gating** (`Frame`) | Removed keyword dependence for paraphrased, non-morphological, and rare long-tail text | Under controlled evaluation on `test_id` + zero-regex `test_id_paraphrase` |

## Key Engineering Switches

- **Kernel construction** (`scripts/build_spectral_kernels.py`):
  - `--method kshape` (default): SBD time-domain alignment → single STFT
  - `--method stft_kmeans` (legacy): direct complex STFT K-Means
- **Sampling anti-pushback** (`scripts/train_plugin.py` / `scripts/train_plugin_t2s_host.py`):
  - `lock_mode="smooth_out"`: output-side blending via remaining noise ratio `λ_t`
  - `lock_mode="hard", t_lock=N`: `val`-selected short-window lock (`N=0` disables locking)
- **Position refinement** (`src/plugin/affine_learner.py`):
  - `use_pos_refine=True/False` (default `False` for checkpoint compatibility)
- **Intent prediction** (`src/plugin/lsih.py`):
  - `mode="segment", n_segments=S` (configurable `3`, `4`, ...)
  - `mode="frame"` (continuous frame-level soft gating over all `33` STFT frames)

## Core Benchmark Summary

- **Synthetic (`Synth-EX`)**: Evaluated across Diffusion (`VerbalTS-Qwen3`) and Flow Matching (`T2S`) hosts on `test_id`, `test_extreme`, `test_morph_sub`, and `test_cf`.
- **Real (`TCEP-Bench`)**: Evaluated on `Transportation` (`N=240`) and `Precipitation` (`N=1000`) covering conditional triggering (`Ext-F1`, `Norm-FAR`, `Sev-Hit`, `Delta-Sev`), spatiotemporal alignment (`Seg-Acc`, `Peak-Loc-MAE`, `Peak-Amp-MAE`), tail utility (`POT-Tail-W1`, `TSTR-Ext-MSE`), and semantic/temporal coherence (`CTTP`, `J-FTSD`, `ACCR-All`, `ACF-MAE`).

See [README.md](README.md) and [outputs/results_table.md](outputs/results_table.md) for full quantitative tables and figures.
