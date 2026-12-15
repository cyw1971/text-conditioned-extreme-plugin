<div align="center">

# SpecEX

**Plug-and-Play Spectral Extreme-Event Control for Frozen Text-Conditioned Time-Series Generators**

[![Paradigms](https://img.shields.io/badge/Paradigms-Diffusion%20%7C%20Flow%20Matching-2563eb.svg)](#main-results)
[![Benchmark](https://img.shields.io/badge/Benchmark-TCEP--Bench-0f766e.svg)](#tcep-bench--intrinsic-vs-extrinsic-evaluation)
[![Dataset](https://img.shields.io/badge/Dataset-Synth--EX-7c3aed.svg)](#synth-ex-benchmark)
[![Changelog](https://img.shields.io/badge/Changelog-CHANGELOG.md-475569.svg)](CHANGELOG.md)

[Project Page](https://cyw1971.github.io/text-conditioned-extreme-plugin/) · [Main Results](#main-results) · [Reproducibility](#reproducibility) · [Changelog](CHANGELOG.md)

</div>

---

**SpecEX** is a lightweight, plug-and-play **STFT frequency-domain intervention plugin (`Π_ψ`, ~0.48–0.72M trainable params)** for **frozen** text-conditioned time-series generators across both **Diffusion (`VerbalTS`)** and **Flow Matching (`T2S`)** paradigms.

### Core Design (Three Unified Components)

| Component | Role | Key Property |
| :--- | :--- | :--- |
| **1. `k-Shape → STFT` Complex Injector (`Π_ψ`)** | Decouples **Intrinsic** low-freq trend (`f = 0, 1`, frozen) from **Extrinsic** event bands (`f ≥ 2`, edited) | Shift-aligned unit-prominence complex kernels (`4.28×` peak retention under sub-frame jitter); operates solely on clean endpoint `x̂₀` |
| **2. Single-Stage `LSIH-Seg3` + `thresh_0.35`** | Zero-regex, waveform-supervised cross-attention intent head (`<40K` params) | Pure text input (no `x̂₀` shortcut leakage); unweighted single-stage training; `thresh_0.35` eliminates soft-probability gain dilution |
| **3. Band-Decoupled Handover (`spec_tlock4`)** | Sampling-time anti-pushback stabilization | Keeps `f ≤ 1` always fresh from host background while protecting `f ≥ 2` extreme structure (avoids seam artifacts of full-time locking) |

![Overview of SpecEX closed-loop spectral intervention](docs/assets/fig_overview_closed_loop.png)

*Closed-loop spectral intervention overview across frozen Diffusion and Flow Matching hosts.*

![Core architecture of the lightweight SpecEX intervention module](docs/assets/fig_plugin_architecture.png)

*Core architecture of the lightweight `Π_ψ` module (interleaved 2D TF block ×3 and multi-kernel STFT fitting).*

---

## Motivation: Why Text Conditioning Smooths Out Local Extremes

On updated `Synth-EX test_extreme` (`N=1000`, `slow_fall_drop`), native **T2S (Flow Matching)** retains only **`0.38×`** of ground-truth high-frequency energy (`f ≥ 2`), **`0.62×`** max slope, and **`39.8%`** threshold-exceeding sequences (`VerbalTS`: `0.69×` / `44.1%`). **SpecEX** lifts `θ_ext` exceedance to **`79.2%`** (`VerbalTS`) and **`49.7%`** (`T2S`).

![Introduction spike-smoothing evidence](docs/assets/fig1_spike_smoothing.png)

---

## `TCEP-Bench v1.0` — Three-Axis Evaluation Protocol

Grounded in **Intrinsic vs. Extrinsic** disentanglement (`TADiff`, ICML 2026) and joint distribution/alignment standards (`ConTSG-Bench`, ICML 2026), **`TCEP-Bench v1.0`** aligns 1-to-1 with STFT band decoupling (`f ≤ 1` vs. `f ≥ 2`) and temporal masking (`1 − m_time` vs. `m_time`). Every main-table metric is universally defined across both synthetic and real benchmarks:

| Evaluation Axis | STFT / Time Counterpart | Question Answered | Core Metrics |
| :--- | :--- | :--- | :--- |
| **Axis I · Intrinsic Preservation** *(Immutable)* | Low-freq `f ≤ 1` & non-event `1 − m_time` | Did the plugin preserve the host's temporal dynamics and overall distribution? | `ACF-MAE ↓`, `FID ↓` |
| **Axis II · Extrinsic Fidelity** *(Mutable)* | High-freq `f ≥ 2` & event window `m_time` | Were requested events faithfully realized in threshold, severity gap, timing, and peak height? | `Ext-Hit ↑`, `Sub-Comp ↑`, `ΔSev ↑`, `Seg-Acc ↑`, `Amp-MAE ↓` |
| **Axis III · Joint Alignment** *(Cross-Modal)* | Full series × full caption | Does the edited series remain globally consistent with the text description? | `CTTP ↑`, `J-FTSD ↓`, `ACCR-All ↑` |

*Metadata-grounded diagnostics (`Synth-EX` only):* **`Topo-Macro-F1`** (4-class equal-weight morphology F1), **`Polarity-Acc`** (peak `+1` vs. trough `-1`), **`Asymmetry-Acc`** (`skewed_surge` vs. `slow_fall_drop` slope-mirror test), and counterfactual **`CF-Mono` / `CF-Bg-Var`** on `test_cf`.

### `Synth-EX` Benchmark

Compared to uniform synthetic benchmarks (e.g., `synth-m`, where attributes are balanced and peak heights cluster around `0.887–1.103`), **`Synth-EX`** provides:
1. **Rare extreme regimes & dual thresholds**: `55% none` / `35% sub-threshold` / `10% extreme` (exceeding `θ_ext = 1.80`);
2. **Asymmetric & polarity-aware morphologies**: `sharp_impulse`, `skewed_surge`, `double_peaks`, `slow_fall_drop` (both positive peaks and negative sags);
3. **Exact event-level ground truth**: per-sample `b_gt`, `r_gt`, `[ev_ts, ev_te]`, topology, polarity, and prominence for zero-error evaluation.

---

## Main Results

Deltas in parentheses are relative to each frozen host baseline **`V0`**.

![Multi-kernel STFT composition with post-mix renormalization and topology supervision](docs/assets/kernel_composition.png)

*Multi-kernel STFT prototype bank and dynamic composition on `Synth-EX` (`slow_fall_drop` replacing quasi-DC `flat_plateau`, `mean ISTFT-STFT energy retention = 0.8215`).*

---

### 1. Updated `Synth-EX` (`slow_fall_drop`) — `TCEP-Bench v1.0` (`seed=0`)

#### Main Three-Axis Results — `VerbalTS-Qwen3` (Diffusion, `is_determin=False`)

| Split | Method | `ACF-MAE ↓` | `FID ↓` | `Ext-Hit ↑` | `Sub-Comp ↑` | `ΔSev ↑` | `Seg-Acc ↑` | `Amp-MAE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `V0` | `0.0047` | `0.368` | `0.075` | `0.951` | `+0.03` | `0.252` | `0.880` | `32.69` | `0.755` | `0.4286` |
| | **`+ KernelFix (4_1)`** | `+0.0669` | `+0.024` | **`+0.237`** | `-0.054` | **`+0.47`** | **`+0.050`** | **`-0.110`** | **`+6.21`** | **`-0.053`** | **`+4.07 pp`** |
| | `+ KernelFix (4_0s)` | `+0.0507` | `+0.019` | `+0.220` | `-0.029` | **`+0.52`** | `+0.042` | `-0.085` | `+5.52` | `-0.046` | **`+4.51 pp`** |
| **`test_extreme`** | `V0` | `0.0387` | `0.434` | `0.085` | `0.938` | `+0.04` | `0.173` | `1.427` | `28.07` | `1.012` | `0.3606` |
| | **`+ KernelFix (4_1)`** | `+0.1163` | `+0.176` | `+0.261` | `-0.093` | `+0.46` | **`+0.045`** | `-0.240` | **`+12.48`** | `+0.101` | `+9.10 pp` |
| | `+ KernelFix (4_0s)` | `+0.1108` | `+0.159` | **`+0.271`** | `-0.076` | **`+0.54`** | `+0.041` | **`-0.244`** | `+11.86` | `+0.091` | **`+9.21 pp`** |
| **`test_morph_sub`** | `V0` | `0.0198` | `0.372` | — | `0.958` | — | `0.229` | `0.575` | `27.56` | `0.910` | `0.4381` |
| | **`+ KernelFix (4_1)`** | `+0.0409` | `+0.032` | — | `-0.048` | — | **`+0.079`** | `-0.039` | **`+6.91`** | **`-0.054`** | `+3.47 pp` |
| | `+ KernelFix (4_0s)` | `+0.0146` | `+0.028` | — | `-0.001` | — | `+0.064` | **`-0.041`** | `+6.25` | `-0.042` | **`+4.62 pp`** |
| **`test_cf`** | `V0` | `0.0160` | `0.350` | `0.096` | `0.984` | `+0.31` | `0.292` | `1.010` | `22.66` | `0.926` | `0.4324` |
| | **`+ KernelFix (4_1)`** | `+0.0687` | `-0.016` | **`+0.644`** | `-0.030` | `+1.63` | **`+0.100`** | **`-0.292`** | **`+11.12`** | **`-0.088`** | **`+7.30 pp`** |
| | `+ KernelFix (4_0s)` | `+0.0581` | **`-0.020`** | **`+0.644`** | `-0.004` | **`+1.79`** | `+0.079` | `-0.259` | `+10.27` | `-0.084` | `+7.26 pp` |

#### Main Three-Axis Results — `T2S-Qwen3` (Flow Matching, `KernelFix 2x` + latent velocity feedback)

| Split | Method | `ACF-MAE ↓` | `FID ↓` | `Ext-Hit ↑` | `Sub-Comp ↑` | `ΔSev ↑` | `Seg-Acc ↑` | `Amp-MAE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `V0` | `0.0629` | `0.222` | `0.123` | `0.966` | `+0.24` | `0.568` | `0.780` | `49.82` | `0.513` | `0.6600` |
| | `+ KernelFix 2x (no_fb)` | `-0.0171` | `-0.031` | `+0.039` | `-0.018` | `+0.07` | `+0.052` | **`-0.017`** | `+5.92` | `-0.085` | `+3.58 pp` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`-0.0373`** | **`-0.043`** | **`+0.185`** | `-0.041` | **`+0.31`** | **`+0.096`** | `-0.002` | **`+8.59`** | **`-0.114`** | **`+6.28 pp`** |
| **`test_extreme`** | `V0` | `0.1053` | `0.343` | `0.189` | `0.926` | `+0.28` | `0.363` | `1.200` | `35.09` | `0.870` | `0.4713` |
| | `+ KernelFix 2x (no_fb)` | `-0.0312` | **`-0.040`** | `+0.070` | `-0.013` | `+0.09` | `+0.087` | `-0.046` | `+11.73` | `-0.091` | `+7.23 pp` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`-0.0722`** | `-0.030` | **`+0.200`** | `-0.028` | **`+0.41`** | **`+0.176`** | **`-0.088`** | **`+21.85`** | **`-0.112`** | **`+15.09 pp`** |
| **`test_morph_sub`** | `V0` | `0.0449` | `0.224` | — | `0.983` | — | `0.631` | `0.508` | `53.95` | `0.673` | `0.7236` |
| | `+ KernelFix 2x (no_fb)` | `-0.0110` | `0.000` | — | `-0.008` | — | `+0.033` | **`-0.018`** | `+4.87` | `-0.043` | **`+2.55 pp`** |
| | **`+ KernelFix 2x (fb_1.0)`** | **`-0.0194`** | **`-0.010`** | — | `-0.018` | — | **`+0.046`** | `+0.005` | **`+4.93`** | **`-0.064`** | `+2.30 pp` |
| **`test_cf`** | `V0` | `0.0486` | `0.251` | `0.356` | `0.986` | `+0.94` | `0.779` | `0.740` | `55.72` | `0.733` | `0.7735` |
| | `+ KernelFix 2x (no_fb)` | `-0.0103` | **`-0.002`** | `+0.044` | `-0.010` | `-0.01` | `+0.015` | `-0.051` | `+5.69` | **`-0.028`** | `+2.06 pp` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`-0.0235`** | `+0.011` | **`+0.192`** | `-0.004` | **`+0.16`** | **`+0.020`** | **`-0.094`** | **`+8.83`** | `-0.027` | **`+3.82 pp`** |

#### `Synth-EX` Diagnostic Suite *(Metadata-Grounded)*

| Host | Split | `Topo-Macro-F1 ↑` *(V0 → Ours)* | `Asymmetry-Acc ↑` *(V0 → Ours)* | `Polarity-Acc ↑` *(V0 → Ours)* | `CF-Mono(Ext>Sub) ↑` *(V0 → Ours)* | `CF-Bg-Var ↓` *(V0 → Ours)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`VerbalTS`** *(4_1)* | `test_id` | `0.158 →` **`0.225`** | `0.548 →` **`0.559`** | `0.525 → 0.515` | — | — |
| | `test_extreme` | `0.186 →` **`0.197`** | `0.538 →` **`0.549`** | `0.553 → 0.534` | — | — |
| | `test_morph_sub` | `0.172 →` **`0.322`** | `0.522 →` **`0.555`** | `0.545 →` **`0.546`** | — | — |
| | `test_cf` | `0.145 →` **`0.446`** | — | `0.560 → 0.517` | `0.532 →` **`0.640`** | `0.1133 → 0.2293` |
| **`T2S`** *(2x fb_1.0)* | `test_id` | `0.182 →` **`0.460`** | `0.615 → 0.606` | `0.525 → 0.523` | — | — |
| | `test_extreme` | `0.178 →` **`0.531`** | `0.618 →` **`0.676`** | `0.575 →` **`0.588`** | — | — |
| | `test_morph_sub` | `0.305 →` **`0.516`** | `0.612 →` **`0.632`** | `0.537 → 0.527` | — | — |
| | `test_cf` | `0.444 →` **`0.640`** | — | `0.668 → 0.664` | `0.808 →` **`0.840`** | `0.0651 → 0.0772` |

---

### 2. Extreme-Event Preservation Showcase (`Transportation` & `Synth-EX`)

![Extreme-event preservation and background restraint on real Transportation and Synth-EX](docs/assets/extreme_preservation.png)

*Same-seed (`seed=0`) rescue comparison for **`diff_lock_4_1`**: real `Transportation` (top row) lifts `Ext-Hit@0.097` (`0.85 → 0.87`), `Sev-Hit@0.16` (`0.75 → 0.77`), and `Seg-Acc` (`0.50 → 0.55`); updated `Synth-EX` with `KernelFix` (bottom row) restores both positive peaks and negative troughs (`Extreme-Hit 0.17 → 0.80`) while preserving sub-threshold compliance (`0.69 → 0.70`) and background trend.*

### 3. Real-World Benchmarks (`TCEP-Bench v1.0`, window-aligned `ExtW/SubW`, `seed=0`)

| Dataset | Method | `ACF-MAE ↓` | `FID ↓` | `ExtW ↑` | `SubW ↑` | `ΔSev ↑` | `Seg-Acc ↑` | `Amp-MAE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Traffic-18k`**<br>*(Caltrans PeMS, Qwen3 host, val-tuned)* | `V0 (VerbalTS-Qwen3)` | `0.0409` | **`0.039`** | `0.497` | `1.000` | `+0.095` | `0.347` | `0.1279` | `40.86` | `0.278` | `0.5792` |
| | **`+ KernelFix (2_1, T=1.0, τ=0.25)`** | **`0.0318`** | `0.045` | **`0.508`** | **`1.000`** | **`+0.099`** | **`0.381`** | **`0.1272`** | **`45.06`** | **`0.244`** | **`0.6097`** |
| **`Transportation`**<br>*(E4GEN 960, thr `0.097`)* | `V0 (VerbalTS)` | **`0.1363`** | **`0.009`** | `0.642` | `0.533` | `-0.121` | `0.511` | `0.1113` | `60.50` | `0.180` | `0.7000` |
| | **`+ SpecEX (old_4_1)`** | `0.1520` | `0.019` | **`0.692`** | `0.533` | **`-0.114`** | **`0.549`** | **`0.1100`** | **`63.80`** | **`0.154`** | **`0.7035`** |
| **`Precipitation (16k)`**<br>*(thr `2.0 mm/hr`, val-tuned)* | `V0 (VerbalTS)` | **`0.0484`** | **`0.107`** | `0.314` | `0.774` | `-0.830` | `0.398` | `4.837` | `35.96` | `0.322` | `0.6857` |
| | **`+ KernelFix (2_1, T=1.0, τ=0.35)`** | `0.0504` | `0.120` | **`0.336`** | `0.774` | **`-0.688`** | **`0.455`** | **`4.837`** | **`37.45`** | **`0.321`** | **`0.7038`** |

---

## Reproducibility

```bash
# 1. Offline k-Shape -> STFT complex prototype kernels
python scripts/build_spectral_kernels.py --method kshape

# 2. Unified single-stage LSIH-Seg3 + thresh_0.35 + spec_tlock4 benchmarks
python scripts/eval_lsih_gain_sharpening.py
python scripts/run_transport_lsih_unified.py
python scripts/eval_handover_methods.py
python scripts/eval_gaussian_lsih.py

# 3. Cross-paradigm Synth-EX hosts & TCEP-Bench evaluation
python scripts/train_verbalts_qwen_host.py && python scripts/train_plugin_qwen_host.py
python scripts/train_t2s_synthex.py && python scripts/train_plugin_t2s_host.py
```

## Layout

```text
src/plugin/           STFT/ISTFT, k-Shape kernels, LSIH-Seg3, SpectralScheduler, affine injector Π_ψ
src/synthex/          Synth-EX generator & CTTP / J-FTSD / ACCR evaluators
scripts/              Training, handover comparison, 3-seed LSIH & TCEP-Bench scripts
docs/                 GitHub Pages site (index.html, assets/)
outputs/              Tracked JSON summaries & diagnostic/distribution PNG figures
```
