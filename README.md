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

**SpecEX** is a lightweight STFT frequency-domain intervention plugin (`Π_ψ`, ~0.48–0.72M trainable parameters) for frozen text-conditioned time-series generators across **Diffusion (`VerbalTS`)** and **Flow Matching (`T2S`)** backbones.

### Core Design

| Component | Role | Key Property |
| :--- | :--- | :--- |
| **1. `k-Shape → STFT` Complex Injector (`Π_ψ`)** | Separates low-frequency trend (`f ≤ 1`, kept fixed) from event bands (`f ≥ 2`, editable) | Shift-aligned unit-prominence complex prototype kernels applied to the clean endpoint `x̂₀` |
| **2. Text Intent Head (`LSIH-Seg3`)** | Cross-attention head (`<40K` params) predicting event regime, topology, and location from text embeddings | Single-stage training with thresholded gating (`thresh_0.35`) to prevent gain dilution |
| **3. Band-Decoupled Handover (`spec_tlock4`)** | Sampling-time stabilization across denoising / integration steps | Keeps `f ≤ 1` updated by the host while locking `f ≥ 2` extreme structure during late steps |

![Overview of SpecEX closed-loop spectral intervention](docs/assets/fig_overview_closed_loop.png)

*Closed-loop spectral intervention overview across frozen Diffusion and Flow Matching hosts.*

![Core architecture of the lightweight SpecEX intervention module](docs/assets/fig_plugin_architecture.png)

*Core architecture of the lightweight `Π_ψ` module (interleaved 2D TF block ×3 and multi-kernel STFT fitting).*

---

## Motivation: Why Text Conditioning Smooths Out Local Extremes

On `Synth-EX test_extreme` (`N=1000`), native **T2S (Flow Matching)** retains only **`0.38×`** of ground-truth high-frequency energy (`f ≥ 2`), **`0.62×`** max slope, and **`39.8%`** threshold-exceeding sequences (`VerbalTS`: `0.69×` / `44.1%`). With polarity-consistent main-lobe projection, **SpecEX** lifts `θ_ext` exceedance to **`72.1%`** (`VerbalTS`) and **`78.9%`** (`T2S`, mean peak `2.65` vs. GT `2.68`).

![Introduction spike-smoothing evidence](docs/assets/fig1_spike_smoothing.png)

---

## `TCEP-Bench v1.0` — Evaluation Protocol

Following **Intrinsic vs. Extrinsic** spectral-temporal disentanglement and joint alignment metrics (`ConTSG-Bench`, ICML 2026), **`TCEP-Bench v1.0`** pairs STFT band decoupling (`f ≤ 1` vs. `f ≥ 2`) with event-window masking (`1 − m_time` vs. `m_time`). Every main-table metric is defined consistently across synthetic and real benchmarks:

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
3. **Event-level ground truth**: per-sample `b_gt`, `r_gt`, `[ev_ts, ev_te]`, topology, polarity, and prominence for direct evaluation.

---

## Main Results

Plugin rows report deltas (`+ / −`) relative to each frozen **Host** baseline (`VerbalTS-Qwen3` or `T2S-Qwen3`).

![Multi-kernel STFT composition with post-mix renormalization and topology supervision](docs/assets/kernel_composition.png)

*Multi-kernel STFT prototype bank and unipolar main-lobe composition on `Synth-EX` (dashed gray: raw `f ≥ 2` ISTFT with sidelobes; solid green: polarity-consistent main-lobe).*

---

### 1. `Synth-EX` — `TCEP-Bench v1.0` (`seed=0`)

#### Main Three-Axis Results — `VerbalTS-Qwen3` (Diffusion, `is_determin=False`)

| Split | Method | `ACF-MAE ↓` | `FID ↓` | `Ext-Hit ↑` | `Sub-Comp ↑` | `ΔSev ↑` | `Seg-Acc ↑` | `Amp-MAE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `VerbalTS-Qwen3` *(Host)* | `0.0047` | `0.368` | `0.075` | `0.951` | `+0.03` | `0.252` | `0.880` | `32.69` | `0.755` | `0.4286` |
| | `+ KernelFix (4_1)` | `+0.0669` | `+0.024` | **`+0.237`** | `-0.054` | **`+0.47`** | **`+0.050`** | **`-0.110`** | **`+6.21`** | **`-0.053`** | `+4.07 pp` |
| | `+ KernelFix (4_0s)` | `+0.0507` | **`+0.019`** | `+0.220` | `-0.029` | **`+0.52`** | `+0.042` | `-0.085` | `+5.52` | `-0.046` | **`+4.51 pp`** |
| | **`+ MainLobe + AWFG (t12_0.85)`** | **`+0.0141`** | `+0.027` | `+0.130` | **`-0.019`** | `+0.26` | `+0.045` | `-0.073` | `+5.34` | `-0.041` | `+4.15 pp` |
| **`test_extreme`** | `VerbalTS-Qwen3` *(Host)* | `0.0387` | `0.434` | `0.085` | `0.938` | `+0.04` | `0.173` | `1.427` | `28.07` | `1.012` | `0.3606` |
| | `+ KernelFix (4_1)` | `+0.1163` | `+0.176` | `+0.261` | `-0.093` | `+0.46` | `+0.045` | `-0.240` | **`+12.48`** | `+0.101` | `+9.10 pp` |
| | `+ KernelFix (4_0s)` | `+0.1108` | `+0.159` | **`+0.271`** | `-0.076` | **`+0.54`** | `+0.041` | **`-0.244`** | `+11.86` | `+0.091` | **`+9.21 pp`** |
| | **`+ MainLobe + AWFG (t12_0.85)`** | **`-0.0213`** | **`+0.099`** | `+0.128` | **`-0.044`** | `+0.19` | **`+0.048`** | `-0.163` | `+9.70` | **`+0.027`** | `+8.11 pp` |
| **`test_morph_sub`** | `VerbalTS-Qwen3` *(Host)* | `0.0198` | `0.372` | — | `0.958` | — | `0.229` | `0.575` | `27.56` | `0.910` | `0.4381` |
| | `+ KernelFix (4_1)` | `+0.0409` | `+0.032` | — | `-0.048` | — | **`+0.079`** | `-0.039` | **`+6.91`** | **`-0.054`** | `+3.47 pp` |
| | `+ KernelFix (4_0s)` | `+0.0146` | **`+0.028`** | — | **`-0.001`** | — | `+0.064` | **`-0.041`** | `+6.25` | `-0.042` | `+4.62 pp` |
| | **`+ MainLobe + AWFG (t20_0.6)`** | **`+0.0058`** | `+0.043` | — | `-0.005` | — | `+0.064` | `-0.032` | `+5.95` | `-0.027` | **`+4.63 pp`** |
| **`test_cf`** | `VerbalTS-Qwen3` *(Host)* | `0.0160` | `0.350` | `0.096` | `0.984` | `+0.31` | `0.292` | `1.010` | `22.66` | `0.926` | `0.4324` |
| | `+ KernelFix (4_1)` | `+0.0687` | `-0.016` | **`+0.644`** | `-0.030` | `+1.63` | **`+0.100`** | `-0.292` | **`+11.12`** | **`-0.088`** | **`+7.30 pp`** |
| | `+ KernelFix (4_0s)` | `+0.0581` | **`-0.020`** | **`+0.644`** | `-0.004` | **`+1.79`** | `+0.079` | `-0.259` | `+10.27` | `-0.084` | `+7.26 pp` |
| | **`+ MainLobe + AWFG (t20_0.6)`** | **`+0.0076`** | `0.000` | `+0.480` | **`-0.004`** | `+0.92` | `+0.078` | **`-0.323`** | `+6.79` | `-0.059` | `+7.15 pp` |

#### Main Three-Axis Results — `T2S-Qwen3` (Flow Matching, `KernelFix 2x` + latent velocity feedback)

| Split | Method | `ACF-MAE ↓` | `FID ↓` | `Ext-Hit ↑` | `Sub-Comp ↑` | `ΔSev ↑` | `Seg-Acc ↑` | `Amp-MAE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `T2S-Qwen3` *(Host)* | `0.0629` | `0.222` | `0.123` | `0.966` | `+0.24` | `0.568` | `0.780` | `49.82` | `0.513` | `0.6600` |
| | `+ KernelFix 2x (no_fb)` | `-0.0171` | `-0.031` | `+0.039` | `-0.018` | `+0.07` | `+0.052` | **`-0.017`** | `+5.92` | `-0.085` | `+3.58 pp` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`-0.0373`** | **`-0.043`** | **`+0.185`** | `-0.041` | **`+0.31`** | **`+0.096`** | `-0.002` | **`+8.59`** | **`-0.114`** | **`+6.28 pp`** |
| **`test_extreme`** | `T2S-Qwen3` *(Host)* | `0.1053` | `0.343` | `0.189` | `0.926` | `+0.28` | `0.363` | `1.200` | `35.09` | `0.870` | `0.4713` |
| | `+ KernelFix 2x (no_fb)` | `-0.0312` | **`-0.040`** | `+0.070` | `-0.013` | `+0.09` | `+0.087` | `-0.046` | `+11.73` | `-0.091` | `+7.23 pp` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`-0.0722`** | `-0.030` | **`+0.200`** | `-0.028` | **`+0.41`** | **`+0.176`** | **`-0.088`** | **`+21.85`** | **`-0.112`** | **`+15.09 pp`** |
| **`test_morph_sub`** | `T2S-Qwen3` *(Host)* | `0.0449` | `0.224` | — | `0.983` | — | `0.631` | `0.508` | `53.95` | `0.673` | `0.7236` |
| | `+ KernelFix 2x (no_fb)` | `-0.0110` | `0.000` | — | `-0.008` | — | `+0.033` | **`-0.018`** | `+4.87` | `-0.043` | **`+2.55 pp`** |
| | **`+ KernelFix 2x (fb_1.0)`** | **`-0.0194`** | **`-0.010`** | — | `-0.018` | — | **`+0.046`** | `+0.005` | **`+4.93`** | **`-0.064`** | `+2.30 pp` |
| **`test_cf`** | `T2S-Qwen3` *(Host)* | `0.0486` | `0.251` | `0.356` | `0.986` | `+0.94` | `0.779` | `0.740` | `55.72` | `0.733` | `0.7735` |
| | `+ KernelFix 2x (no_fb)` | `-0.0103` | **`-0.002`** | `+0.044` | `-0.010` | `-0.01` | `+0.015` | `-0.051` | `+5.69` | **`-0.028`** | `+2.06 pp` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`-0.0235`** | `+0.011` | **`+0.192`** | `-0.004` | **`+0.16`** | **`+0.020`** | **`-0.094`** | **`+8.83`** | `-0.027` | **`+3.82 pp`** |

#### Polarity-Consistent Main-Lobe Projection (`MainLobe`, `seed=0`, deltas vs. `Host`)

Eliminates band-limited (`f ≥ 2`) opposite-polarity sidelobes without modifying `f ≤ 1` background frequencies:

| Host | Split | `ACF-MAE ↓` | `FID ↓` | `Ext ↑` *(classifier)* | `Sub ↑` *(classifier)* | `Seg-Acc ↑` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VerbalTS`** *(4_1 + MainLobe)* | `test_id` | `+0.0181` *(vs `+0.0669`)* | `+0.039` | **`+0.502`** | **`+0.084`** | **`+0.037`** | **`+4.95`** | **`-0.030`** | **`+3.85 pp`** |
| | `test_extreme` | **`-0.0104`** *(vs `+0.1163`)* | `+0.129` | **`+0.418`** | `-0.021` | **`+0.040`** | **`+8.69`** | `+0.059` | **`+7.96 pp`** |
| | `test_morph_sub` | `+0.0094` *(vs `+0.0409`)* | `+0.050` | — | **`+0.159`** | **`+0.078`** | **`+6.42`** | **`-0.028`** | **`+5.33 pp`** |
| | `test_cf` | `+0.0087` *(vs `+0.0687`)* | `+0.005` | **`+0.716`** | **`+0.244`** | **`+0.074`** | **`+6.21`** | **`-0.056`** | **`+6.69 pp`** |
| **`T2S 2x`** *(fb_1.0 + MainLobe)* | `test_id` | **`-0.0273`** | **`-0.055`** | **`+0.464`** | **`+0.022`** | **`+0.077`** | **`+7.22`** | **`-0.109`** | **`+5.43 pp`** |
| | `test_extreme` | **`-0.0623`** | **`-0.066`** | **`+0.399`** | `-0.089` | **`+0.143`** | **`+18.13`** | **`-0.128`** | **`+12.76 pp`** |
| | `test_morph_sub` | **`-0.0097`** | **`-0.019`** | — | **`+0.025`** | **`+0.035`** | **`+3.43`** | **`-0.045`** | **`+2.05 pp`** |
| | `test_cf` | **`-0.0136`** | **`-0.022`** | **`+0.364`** | **`+0.182`** | **`+0.026`** | **`+7.75`** | **`-0.053`** | **`+3.90 pp`** |

#### Adaptive Endpoint Feedback (`AWFG`, inspired by `AST 2027`, `MainLobe`, `seed=0`, deltas vs. `Host`)

Replacing fixed `α_fb = 1.0` with bounded discrepancy-aware gating `α_fb = λ_fb (1 − exp(−κ_fb · d))`:

| Host | Split | Config | `ACF-MAE ↓` | `FID ↓` | `J-FTSD ↓` | `CTTP ↑` | `Ext-Hit ↑` | `Dbl-Recall ↑` | `ACCR-All ↑` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VerbalTS`** | `test_id` | `t20_fixed_1.0` | `+0.0181` | `+0.040` | `-0.030` | `+4.95` | `+0.502` | `+0.301` | `+3.85 pp` |
| | | **`t12_awfg_0.85`** | **`+0.0141`** | `+0.027` | `-0.041` | **`+5.34`** | **`+0.515`** | **`+0.319`** | **`+4.15 pp`** |
| | | **`t20_awfg_0.6`** | `+0.0142` | **`+0.025`** | **`-0.042`** | `+5.31` | `+0.507` | **`+0.319`** | `+4.02 pp` |
| | `test_extreme` | `t20_fixed_1.0` | `-0.0104` | `+0.129` | `+0.059` | `+8.69` | **`+0.418`** | `+0.263` | `+7.96 pp` |
| | | **`t12_awfg_0.85`** | **`-0.0213`** | **`+0.099`** | **`+0.027`** | **`+9.70`** | `+0.410` | **`+0.280`** | **`+8.11 pp`** |
| | `test_morph_sub` | `t20_fixed_1.0` | `+0.0094` | `+0.050` | **`-0.028`** | **`+6.42`** | — | **`+0.317`** | **`+5.33 pp`** |
| | | **`t12_awfg_0.85`** | **`+0.0059`** | **`+0.042`** | `-0.027` | `+5.95` | — | `+0.273` | `+4.62 pp` |
| | `test_cf` | `t20_fixed_1.0` | `+0.0087` | `+0.005` | `-0.056` | `+6.21` | `+0.716` | `+0.396` | `+6.69 pp` |
| | | **`t20_awfg_0.6`** | **`+0.0076`** | **`0.000`** | **`-0.059`** | **`+6.79`** | **`+0.776`** | **`+0.444`** | **`+7.15 pp`** |
| **`T2S 2x`** | `test_extreme` | `t20_fixed_1.0` | **`-0.0623`** | **`-0.066`** | **`-0.128`** | **`+18.13`** | **`+0.399`** | `-0.105` | **`+12.76 pp`** |
| | | **`t20_l1.0_k50`** | `-0.0541` | `-0.065` | `-0.116` | `+15.62` | `+0.355` | **`-0.082`** | `+11.00 pp` |
| | `test_cf` | `t20_fixed_1.0` | **`-0.0136`** | `-0.022` | **`-0.053`** | **`+7.75`** | **`+0.364`** | `-0.162` | **`+3.90 pp`** |
| | | **`t20_l0.85_k50`** | `-0.0085` | **`-0.032`** | **`-0.053`** | `+5.25` | `+0.252` | **`-0.142`** | `+2.72 pp` |

#### `Synth-EX` Diagnostic Suite *(Metadata-Grounded, Appendix / Synth-EX Only)*

| Host | Split | `Topo-Macro-F1 ↑` *(Host → Ours)* | `Asymmetry-Acc ↑` *(Host → Ours)* | `Polarity-Acc ↑` *(Host → Ours)* | `CF-Mono(Ext>Sub) ↑` *(Host → Ours)* | `CF-Bg-Var ↓` *(Host → Ours)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`VerbalTS`** *(4_1)* | `test_id` | `0.158 →` **`0.225`** | `0.548 →` **`0.559`** | `0.525 → 0.515` | — | — |
| | `test_extreme` | `0.186 →` **`0.197`** | `0.538 →` **`0.549`** | `0.553 → 0.534` | — | — |
| | `test_morph_sub` | `0.172 →` **`0.322`** | `0.522 →` **`0.555`** | `0.545 →` **`0.546`** | — | — |
| | `test_cf` | `0.145 →` **`0.446`** | — | `0.560 → 0.517` | `0.464 →` **`0.888`** *(ML: `0.828`)* | `0.1099 → 0.1713` *(ML: `0.1226`)* |
| **`T2S`** *(2x fb_1.0)* | `test_id` | `0.182 →` **`0.460`** | `0.615 → 0.606` | `0.525 → 0.523` | — | — |
| | `test_extreme` | `0.178 →` **`0.531`** | `0.618 →` **`0.676`** | `0.575 →` **`0.588`** | — | — |
| | `test_morph_sub` | `0.305 →` **`0.516`** | `0.612 →` **`0.632`** | `0.537 → 0.527` | — | — |
| | `test_cf` | `0.444 →` **`0.640`** | — | `0.668 → 0.664` | `0.900 → 0.860` *(ML: `0.876`)* | `0.0456 → 0.0496` *(ML: `0.0468`)* |

---

### 2. Extreme-Event Preservation Showcase (`Traffic-18k` & `Synth-EX`)

![Extreme-event preservation and background restraint on real Traffic-18k and Synth-EX](docs/assets/extreme_preservation.png)

*Same-seed (`seed=0`) rescue comparison: real `Traffic-18k` (top row, `KernelFix, g=1.30`) lifts `ExtW` (`0.50 → 0.53`), `Seg-Acc` (`0.35 → 0.42`), and `ACCR-All` (`0.58 → 0.64`); `Synth-EX` with `MainLobe` (bottom row) restores both positive peaks (`#521, r=0.97`) and negative troughs (`#33, r=0.89`) without sidelobe ringing (`test_id`: `Ext-Hit 0.17 → 0.67`, `Sub-Comp 0.69 → 0.77`, `ACCR-All 0.43 → 0.47`).*

### 3. Real-World Benchmarks (`TCEP-Bench v1.0`, unified 10 metrics, `seed=0`, deltas vs. `Host`)

| Dataset | Method | `ACF-MAE ↓` | `FID ↓` | `Ext-Hit ↑` | `Sub-Comp ↑` | `ΔSev ↑` | `Seg-Acc ↑` | `Amp-MAE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Traffic-18k`**<br>*(Caltrans PeMS, `val`-tuned)* | `VerbalTS-Qwen3` *(Host)* | `0.0409` | `0.042` | `0.497` | `1.000` | `+0.095` | `0.347` | `0.1279` | `40.31` | `0.287` | `0.5785` |
| | **`+ KernelFix (2_1, 𝒯_k=1.0, τ_ext=0.25, κ_g=1.30)`** | **`-0.0226`** | `+0.013` | **`+0.032`** | **`0.000`** | **`+0.011`** | **`+0.075`** | **`-0.0013`** | **`+7.94`** | **`-0.059`** | **`+6.02 pp`** |
| | `T2S-Qwen3` *(Host, `cfg=1.5`)* | `0.1391` | `0.113` | `0.654` | `1.000` | `+0.132` | `0.494` | `0.1044` | `46.15` | `0.298` | `0.6595` |
| | **`+ KernelFix (FT, t_on=12, κ_g=1.30, MainLobe, clip≥0)`** | `+0.0540` | `0.000` | **`+0.051`** | `0.000` | **`+0.003`** | **`+0.121`** | **`-0.0047`** | **`+7.53`** | **`-0.063`** | **`+3.38 pp`** |
| **`Precipitation-16k`**<br>*(Hydrology, thr `2.0 mm/hr`, `val`-tuned)* | `VerbalTS` *(Host)* | `0.0484` | `0.109` | `0.314` | `0.774` | `-0.830` | `0.398` | `4.837` | `34.64` | `0.330` | `0.6843` |
| | **`+ KernelFix (2_1, 𝒯_k=1.0, τ_ext=0.35, κ_g=1.30, clip≥0)`** | **`-0.0062`** | **`-0.025`** | **`+0.032`** | `0.000` | **`+0.209`** | **`+0.078`** | `+0.004` | **`+4.14`** | **`-0.049`** | **`+2.74 pp`** |
| | `T2S-Qwen3` *(Host, `cfg=1.0`)* | `0.2971` | `0.716` | `0.156` | `0.966` | `+0.514` | `0.442` | `4.879` | `19.05` | `0.958` | `0.7430` |
| | **`+ KernelFix (FT, t_on=30, latent-AWFG, κ_g=1.30, MainLobe, clip≥0)`** | **`-0.1541`** | **`-0.323`** | **`+0.143`** | **`+0.004`** | **`+1.317`** | **`+0.299`** | **`-0.237`** | **`+17.22`** | **`-0.402`** | **`+10.25 pp`** |
| **`HH-POWER-16k`**<br>*(UCI Energy, thr `2.4905 kW`, `val`-tuned)* | `VerbalTS-Qwen3` *(Host)* | `0.1549` | `0.087` | `0.164` | `0.790` | `-0.515` | `0.318` | `2.196` | `40.96` | `0.516` | `0.6673` |
| | **`+ KernelFix (2_1, 𝒯_k=0.25, τ_ext=0.25)`** | `+0.0128` | **`-0.004`** | **`+0.021`** | **`0.000`** | **`+0.057`** | **`+0.042`** | **`-0.028`** | **`+2.19`** | **`-0.031`** | **`+3.72 pp`** |
| | `T2S-Qwen3` *(Host, `cfg=1.0`)* | `0.0977` | `0.363` | `0.151` | `0.990` | `+0.276` | `0.617` | `2.042` | `51.99` | `0.655` | `0.7370` |
| | **`+ KernelFix (FT, t_on=12, κ_g=1.30, MainLobe, clip≥0)`** | **`-0.0153`** | **`-0.161`** | **`+0.067`** | `0.000` | **`+0.255`** | `-0.025` | **`-0.130`** | **`+12.09`** | **`-0.247`** | **`+12.35 pp`** |

> *Note on `T2S-Qwen3` real-world runs:* After calibrating `cfg_scale` on `val` (`1.5` on `Traffic-18k`, `1.0` on `Precipitation-16k` and `HH-POWER-16k`) and performing scale-matched lightweight plugin fine-tuning (15 epochs on the calibrated host's `x0_hat`), `KernelFix` achieves strong gains across all 3 real-world Flow Matching benchmarks: **10/10 metrics** on `Precipitation-16k` (`Ext-Hit +0.143`, `ACCR-All +10.25 pp`, `ACF-MAE −0.1541`), **8/10 + 1 tie** on `HH-POWER-16k` (`Ext-Hit +0.067`, `ACCR-All +12.35 pp`, `J-FTSD −0.247`), and **7/10 + 2 ties** on `Traffic-18k` (`Ext-Hit +0.051`, `Seg-Acc +0.121`, `CTTP +7.53`, `ACCR-All +3.38 pp`).

---

## Reproducibility

```bash
# 1. Build Synth-EX and k-Shape -> STFT complex prototype kernels
python scripts/data/build_synthex.py
python scripts/data/cache_qwen_tokens.py
python scripts/kernels/build_spectral_kernels.py --method kshape

# 2. Train evaluators and frozen hosts (Diffusion & Flow Matching)
python scripts/train/train_synthex_evaluators.py
python scripts/train/train_verbalts_qwen_host.py
python scripts/train/train_t2s_synthex.py

# 3. Train KernelFix plugins and run TCEP-Bench v1.0
python scripts/eval/run_synthex_unified_both.py
python scripts/train/train_t2s_kfix_2x.py
python scripts/eval/eval_tcep_bench_v1.py

# 4. Real-world benchmarks (Traffic-18k & Precipitation 16k)
python scripts/data/prepare_traffic_18k.py
python scripts/train/run_traffic18k_pipeline.py
python scripts/train/tune_precip_val.py
```

## Layout

```text
src/
  plugin/             STFT/ISTFT, k-Shape kernels, LSIH-Seg3, SpectralScheduler, injector Π_ψ
  synthex/            Synth-EX generator & CTTP / J-FTSD / ACCR evaluators
scripts/
  data/               Dataset generation & Qwen3 token caching
  kernels/            Offline k-Shape -> STFT prototype kernel builders
  train/              Evaluator, host, and KernelFix plugin training
  eval/               TCEP-Bench v1.0 and cross-paradigm evaluation
  vis/                Motivation, kernel composition, and showcase figures
  archive/            Superseded V1–V3.1 iterations, sweeps, and baselines
data/                 Dataset metadata (meta.json; raw arrays kept locally)
outputs/              Tracked JSON summaries & plots (see outputs/README.md)
docs/                 GitHub Pages site (index.html, assets/)
```
