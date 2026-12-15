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

---

## Motivation: Why Text Conditioning Smooths Out Local Extremes

On updated `Synth-EX test_extreme` (`N=1000`, `slow_fall_drop`), native **T2S (Flow Matching)** retains only **`0.38×`** of ground-truth high-frequency energy (`f ≥ 2`), **`0.62×`** max slope, and **`39.8%`** threshold-exceeding sequences (`VerbalTS`: `0.69×` / `44.1%`). **SpecEX** lifts `θ_ext` exceedance to **`79.2%`** (`VerbalTS`) and **`49.7%`** (`T2S`).

![Introduction spike-smoothing evidence](docs/assets/fig1_spike_smoothing.png)

---

## `TCEP-Bench v1.0` — Three-Axis Evaluation Protocol

Grounded in **Intrinsic vs. Extrinsic** disentanglement (`TADiff`, ICML 2026) and joint distribution/alignment standards (`ConTSG-Bench`, ICML 2026), **`TCEP-Bench v1.0`** aligns 1-to-1 with STFT band decoupling (`f ≤ 1` vs. `f ≥ 2`) and temporal masking (`1 − m_time` vs. `m_time`). Every main-table metric is universally defined across both synthetic and real benchmarks:

| Evaluation Axis | STFT / Time Counterpart | Question Answered | Core Metrics |
| :--- | :--- | :--- | :--- |
| **Axis I · Intrinsic Preservation** *(Immutable)* | Low-freq `f ≤ 1` & non-event `1 − m_time` | Did the plugin preserve the host's trend, seasonality, dynamics, and background? | `LF-Drift ↓` *(paired)*, `Bg-Drift ↓` *(paired)*, `ACF-MAE ↓`, `FID ↓` |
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

| Split | Method | `LF-Drift ↓` | `Bg-Drift ↓` | `ACF-MAE ↓` | `FID ↓` | `Ext-Hit ↑` | `Sub-Comp ↑` | `ΔSev ↑` | `Seg-Acc ↑` | `Amp-MAE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `V0` | `0.000` | `0.000` | **`0.0047`** | **`0.368`** | `0.075` | **`0.951`** | `+0.03` | `0.252` | `0.880` | `32.69` | `0.755` | `0.4286` |
| | **`+ KernelFix (4_1)`** | `0.020` | `0.077` | `0.0716` | `0.392` | **`0.312`** | `0.897` | `+0.50` | **`0.302`** | **`0.770`** | **`38.90`** | **`0.702`** | `0.4693` |
| | `+ KernelFix (4_0s)` | **`0.017`** | **`0.062`** | `0.0554` | `0.387` | `0.295` | `0.922` | **`+0.55`** | `0.294` | `0.795` | `38.21` | `0.709` | **`0.4737`** |
| **`test_extreme`** | `V0` | `0.000` | `0.000` | **`0.0387`** | **`0.434`** | `0.085` | **`0.938`** | `+0.04` | `0.173` | `1.427` | `28.07` | **`1.012`** | `0.3606` |
| | **`+ KernelFix (4_1)`** | `0.062` | `0.273` | `0.1550` | `0.610` | `0.346` | `0.845` | `+0.50` | **`0.218`** | `1.187` | **`40.55`** | `1.113` | `0.4516` |
| | `+ KernelFix (4_0s)` | **`0.061`** | **`0.262`** | `0.1495` | `0.593` | **`0.356`** | `0.862` | **`+0.58`** | `0.214` | **`1.183`** | `39.93` | `1.103` | **`0.4527`** |
| **`test_morph_sub`** | `V0` | `0.000` | `0.000` | **`0.0198`** | **`0.372`** | — | **`0.958`** | — | `0.229` | `0.575` | `27.56` | `0.910` | `0.4381` |
| | **`+ KernelFix (4_1)`** | `0.005` | `0.021` | `0.0607` | `0.404` | — | `0.910` | — | **`0.308`** | `0.536` | **`34.47`** | **`0.856`** | `0.4728` |
| | `+ KernelFix (4_0s)` | **`0.002`** | **`0.007`** | `0.0344` | `0.400` | — | `0.957` | — | `0.293` | **`0.534`** | `33.81` | `0.868` | **`0.4843`** |
| **`test_cf`** | `V0` | `0.000` | `0.000` | **`0.0160`** | `0.350` | `0.096` | **`0.984`** | `+0.31` | `0.292` | `1.010` | `22.66` | `0.926` | `0.4324` |
| | **`+ KernelFix (4_1)`** | `0.015` | `0.077` | `0.0847` | `0.334` | **`0.740`** | `0.954` | `+1.94` | **`0.392`** | **`0.718`** | **`33.78`** | **`0.838`** | **`0.5054`** |
| | `+ KernelFix (4_0s)` | **`0.014`** | **`0.075`** | `0.0741` | **`0.330`** | **`0.740`** | `0.980` | **`+2.10`** | `0.371` | `0.751` | `32.93` | `0.842` | `0.5050` |

#### Main Three-Axis Results — `T2S-Qwen3` (Flow Matching, `KernelFix 2x` + latent velocity feedback)

| Split | Method | `LF-Drift ↓` | `Bg-Drift ↓` | `ACF-MAE ↓` | `FID ↓` | `Ext-Hit ↑` | `Sub-Comp ↑` | `ΔSev ↑` | `Seg-Acc ↑` | `Amp-MAE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `V0` | `0.000` | `0.000` | `0.0629` | `0.222` | `0.123` | **`0.966`** | `+0.24` | `0.568` | `0.780` | `49.82` | `0.513` | `0.6600` |
| | `+ KernelFix 2x (no_fb)` | **`0.008`** | **`0.014`** | `0.0458` | `0.191` | `0.162` | `0.948` | `+0.31` | `0.620` | **`0.763`** | `55.74` | `0.428` | `0.6958` |
| | **`+ KernelFix 2x (fb_1.0)`** | `0.069` | `0.052` | **`0.0256`** | **`0.179`** | **`0.308`** | `0.925` | **`+0.55`** | **`0.664`** | `0.778` | **`58.41`** | **`0.399`** | **`0.7228`** |
| **`test_extreme`** | `V0` | `0.000` | `0.000` | `0.1053` | `0.343` | `0.189` | **`0.926`** | `+0.28` | `0.363` | `1.200` | `35.09` | `0.870` | `0.4713` |
| | `+ KernelFix 2x (no_fb)` | **`0.017`** | **`0.032`** | `0.0741` | **`0.303`** | `0.259` | `0.913` | `+0.37` | `0.450` | `1.154` | `46.82` | `0.779` | `0.5436` |
| | **`+ KernelFix 2x (fb_1.0)`** | `0.157` | `0.136` | **`0.0331`** | `0.313` | **`0.389`** | `0.898` | **`+0.69`** | **`0.539`** | **`1.112`** | **`56.94`** | **`0.758`** | **`0.6222`** |
| **`test_morph_sub`** | `V0` | `0.000` | `0.000` | `0.0449` | `0.224` | — | **`0.983`** | — | `0.631` | `0.508` | `53.95` | `0.673` | `0.7236` |
| | `+ KernelFix 2x (no_fb)` | **`0.003`** | **`0.006`** | `0.0339` | `0.224` | — | `0.975` | — | `0.664` | **`0.490`** | `58.82` | `0.630` | **`0.7491`** |
| | **`+ KernelFix 2x (fb_1.0)`** | `0.025` | `0.017` | **`0.0255`** | **`0.214`** | — | `0.965` | — | **`0.677`** | `0.513` | **`58.88`** | **`0.609`** | `0.7466` |
| **`test_cf`** | `V0` | `0.000` | `0.000` | `0.0486` | `0.251` | `0.356` | **`0.986`** | `+0.94` | `0.779` | `0.740` | `55.72` | `0.733` | `0.7735` |
| | `+ KernelFix 2x (no_fb)` | **`0.003`** | **`0.006`** | `0.0383` | **`0.249`** | `0.400` | `0.976` | `+0.93` | `0.794` | `0.689` | `61.41` | **`0.705`** | `0.7941` |
| | **`+ KernelFix 2x (fb_1.0)`** | `0.032` | `0.020` | **`0.0251`** | `0.262` | **`0.548`** | `0.982` | **`+1.10`** | **`0.799`** | **`0.646`** | **`64.55`** | `0.706` | **`0.8117`** |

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

### 3. Real-World Benchmarks (`TCEP-Bench`)

#### `Transportation` (`train=960 / val=120 / test=240`, threshold `0.097`)
| Method | `Ext-F1 ↑` | `Norm-FAR ↓` | `Sev-Hit ↑` | `Delta-Sev ↑` | `Seg-Acc ↑` | `Peak-Amp-MAE ↓` | `POT-Tail-W1 ↓` | `TSTR-Ext-MSE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` | `ACF-MAE ↓` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GT (Oracle)` | `1.0000` | `0.0000` | `1.0000` | `+0.0893` | `1.0000` | `0.0000` | `0.0000` | `0.7080` | `73.28` | `0.0477` | `0.8368` | `0.0000` |
| `VerbalTS` | `0.8246` | `0.5000` | `0.8396` | **`-0.0445`** | `0.5038` | `0.3291` | `0.0491` | `0.7359` | **`41.23`** | **`0.3109`** | `0.6604` | **`0.1415`** |
| `V3.1 (t_lock=4)` | **`0.8596`** | **`0.4231`** | **`0.9811`** | **`+0.1064`** | **`0.6842`** | `0.1872` | `0.0327` | **`0.7119`** | `36.40` | `0.4535` | **`0.7007`** | `0.2483` |
| **`V3.1 (smooth_out)`** | `0.8323` | **`0.4231`** | `0.8208` | **`+0.0960`** | `0.5714` | **`0.1727`** | **`0.0314`** | `0.7265` | `39.65` | `0.3248` | `0.6674` | **`0.1417`** |

#### `Precipitation` (`train=16000 / val=1500 / test=1000`, threshold `2.0 mm/hr`, event-grounded cues)
| Method | `Ext-F1 ↑` | `Norm-FAR ↓` | `Seg-Acc ↑` | `Peak-Loc-MAE ↓` | `Peak-Amp-MAE ↓` | `POT-Tail-W1 ↓` | `TSTR-Ext-MSE ↓` | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` | `ACF-MAE ↓` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GT (Oracle)` | `1.0000` | `0.0000` | `1.0000` | `0.00` | `0.00` | `0.0000` | `1.1118` | `74.16` | `0.0161` | `0.9250` | `0.0000` |
| `VerbalTS` | `0.8672` | **`0.1854`** | `0.3477` | `39.85` | `11.00` | `0.9619` | **`1.1478`** | `31.34` | **`0.3721`** | `0.6683` | `0.0550` |
| `V3.1 (t_lock=4)` | **`0.8942`** | `0.1945` | **`0.5038`** | **`31.57`** | `7.53` | **`0.7364`** | `1.4377` | **`31.51`** | `0.4760` | **`0.7030`** | `0.0547` |
| **`V3.1 (smooth_out)`** | `0.8408` | `0.1945` | `0.4023` | `36.48` | **`7.06`** | `0.7861` | `1.1962` | `29.96` | `0.3997` | `0.6720` | **`0.0486`** |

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
