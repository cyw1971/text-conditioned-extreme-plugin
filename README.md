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

## `TCEP-Bench` — Intrinsic vs. Extrinsic Evaluation

Mirroring our STFT frequency decoupling, **TCEP-Bench** (Text-Conditioned Extreme Preservation Benchmark) separates every evaluation into two orthogonal axes:

| Evaluation Axis | STFT Counterpart | Question Answered | Metrics |
| :--- | :--- | :--- | :--- |
| **Intrinsic Preservation** *(Background / Immutable)* | Low-freq band `f ≤ 1` & non-event windows | Did the plugin preserve global distribution, temporal dynamics, and non-event segments? | `ACF-MAE ↓`, `FTR ↓` (Normal False Trigger), `FID ↓`, `J-FTSD ↓`, `Non-Target Drift MSE ↓` |
| **Extrinsic Fidelity** *(Extreme Event / Mutable)* | Event band `f ≥ 2` inside event windows | Did the plugin faithfully generate extreme spikes, severity ordering, morphology, and timing? | `Extreme-Hit ↑`, `Sub-Comp ↑`, `Seg-Acc ↑`, `Peak-Amp-MAE ↓`, `POT-Tail-W1 ↓`, `Delta-Sev ↑`, `TSTR-Ext-MSE ↓` |
| **Joint Alignment** | Cross-modal | Do generated series remain semantically aligned with the full text description? | `CTTP ↑`, `ACCR-All ↑` |

### `Synth-EX` Benchmark

Compared to uniform synthetic benchmarks (e.g., `synth-m`, where attributes are balanced and peak heights cluster around `0.887–1.103`), **`Synth-EX`** provides:
1. **Rare extreme regimes & dual thresholds**: `55% none` / `35% sub-threshold` / `10% extreme` (exceeding `θ_ext = 1.80`);
2. **Asymmetric & polarity-aware morphologies**: `sharp_impulse`, `skewed_surge`, `double_peaks`, `slow_fall_drop` (both positive peaks and negative sags);
3. **Exact event-level ground truth**: per-sample `b_gt`, `r_gt`, `[ev_ts, ev_te]`, topology, polarity, and prominence for zero-error evaluation.

---

## Main Results

Deltas in parentheses are relative to each frozen host baseline **`V0`**.

### 1. Unified Zero-Regex `SpecEX` (`LSIH-Seg3 + thresh_0.35`, Diffusion)

| Dataset | Mode | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` | `Extreme-Hit ↑` | `Sub-Comp ↑` | `FTR ↓` | `Seg-Acc ↑` | `ACF-MAE ↓` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Transportation`** *(3-seed)* | `spec_tlock4` | **`+1.80`** (`27.38→29.18`) | **`-0.004`** (`0.379→0.375`) | **`+1.28 pp`** (`0.6606→0.6734`) | **`+9.92 pp`** (`0.6718→0.7710`) | `-0.52 pp` (`0.2344→0.2292`) | `+0.32 pp` (`0.2514→0.2546`) | **`+0.75 pp`** (`0.5113→0.5188`) | `+0.0135` (`0.1336→0.1471`) |
| **`Precipitation (16k)`** *(3-seed)* | `spec_tlock4` | **`+0.76`** (`36.60→37.36`) | `+0.006` (`0.290→0.296`) | **`+0.55 pp`** (`0.6851→0.6906`) | **`+2.42 pp`** (`0.2995→0.3237`) | **`+2.01 pp`** (`0.4825→0.5026`) | **`-0.05 pp`** (`0.2136→0.2131`) | **`+4.45 pp`** (`0.3697→0.4142`) | `+0.0014` (`0.0481→0.0495`) |
| **`Precipitation (16k)`** *(3-seed)* | `t_lock4` | **`+1.70`** (`36.60→38.30`) | `+0.049` (`0.290→0.339`) | **`+1.32 pp`** (`0.6851→0.6983`) | **`+11.60 pp`** (`0.2995→0.4155`) | **`+11.71 pp`** (`0.4825→0.5996`) | `+0.14 pp` (`0.2136→0.2150`) | **`+9.65 pp`** (`0.3697→0.4662`) | `+0.0040` (`0.0481→0.0521`) |
| **`Synth-EX`** *(`test_id`, 1-seed)* | `spec_tlock4` | **`+2.90`** (`38.68→41.58`) | **`-0.023`** (`0.627→0.604`) | **`+2.34 pp`** (`0.4574→0.4808`) | **`+28.51 pp`** (`0.2766→0.5617`) | **`+3.59 pp`** (`0.6979→0.7338`) | **`-1.15 pp`** (`0.6322→0.6207`) | — | `-0.0059` (vs `smooth_out`) |
| **`Synth-EX`** *(`slow_fall_drop`, `seed=0`)* | `KernelFix + diff_lock_4_1` | **`+6.18`** (`32.69→38.87`) | **`-0.053`** (`0.755→0.702`) | **`+4.21 pp`** (`0.4286→0.4707`) | **`+62.98 pp`** (`0.1702→0.8000`) | **`+1.66 pp`** (`0.6869→0.7034`) | `-0.24 pp` (`0.6498→0.6474`) | **`+5.10 pp`** (`0.2523→0.3033`) | `0.0719` |
| **`Synth-EX`** *(`slow_fall_drop`, `seed=0`)* | `KernelFix + diff_lock_4_0s` | **`+5.56`** (`32.69→38.25`) | **`-0.045`** (`0.755→0.710`) | **`+4.50 pp`** (`0.4286→0.4736`) | **`+61.70 pp`** (`0.1702→0.7872`) | **`+7.86 pp`** (`0.6869→0.7655`) | `-0.18 pp` (`0.6498→0.6480`) | **`+4.20 pp`** (`0.2523→0.2943`) | `0.0543` |

![Multi-kernel STFT composition with post-mix renormalization and topology supervision](docs/assets/kernel_composition.png)

*Multi-kernel STFT prototype bank and dynamic composition on `Synth-EX` (`slow_fall_drop` replacing quasi-DC `flat_plateau`, `mean ISTFT-STFT energy retention = 0.8215`).*

---

### 2. Updated `Synth-EX` (`slow_fall_drop`) — Unified `KernelFix + diff_lock_4_1` (All 4 Splits, `seed=0`)

#### Frozen `VerbalTS-Qwen3` Host (Diffusion, `is_determin=False`)

| Split | Method | `CTTP ↑` | `J-FTSD ↓` | `FID ↓` | `ACCR-All ↑` | `Extreme-Hit ↑` | `Sub-Comp ↑` | `Dbl-Recall ↑` | `FTR ↓` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `V0 (VerbalTS-Qwen3)` | `32.69` | `0.755` | `0.368` | `0.4286` | `0.1702` | `0.6869` | `0.1170` | `0.6498` |
| | **`+ KernelFix (diff_lock_4_1)`** | **`38.90`** (`+6.21`) | **`0.702`** (`-0.053`) | `0.392` (`+0.024`) | `0.4693` (`+4.07 pp`) | **`0.8000`** (`+62.98 pp`) | `0.7034` (`+1.66 pp`) | **`0.5053`** (`+38.83 pp`) | `0.6474` (`-0.24 pp`) |
| | `+ KernelFix (diff_lock_4_0s)` | `38.21` (`+5.52`) | `0.709` (`-0.046`) | **`0.387`** (`+0.019`) | **`0.4737`** (`+4.51 pp`) | `0.7872` (`+61.70 pp`) | **`0.7697`** (`+8.28 pp`) | `0.4468` (`+32.98 pp`) | **`0.6462`** (`-0.36 pp`) |
| **`test_extreme`** | `V0 (VerbalTS-Qwen3)` | `28.07` | **`1.012`** | **`0.434`** | `0.3606` | `0.2348` | **`0.6604`** | `0.1567` | `0.7849` |
| | **`+ KernelFix (diff_lock_4_1)`** | **`40.55`** (`+12.48`) | `1.113` (`+0.100`) | `0.610` (`+0.177`) | `0.4516` (`+9.10 pp`) | **`0.7682`** (`+53.34 pp`) | `0.5151` (`-14.53 pp`) | **`0.4776`** (`+32.09 pp`) | `0.7686` (`-1.63 pp`) |
| | `+ KernelFix (diff_lock_4_0s)` | `39.93` (`+11.86`) | `1.103` (`+0.091`) | `0.593` (`+0.159`) | **`0.4527`** (`+9.21 pp`) | `0.7536` (`+51.88 pp`) | `0.5774` (`-8.30 pp`) | `0.4254` (`+26.87 pp`) | **`0.7618`** (`-2.31 pp`) |
| **`test_morph_sub`** | `V0 (VerbalTS-Qwen3)` | `27.56` | `0.910` | **`0.372`** | `0.4381` | — | `0.6667` | `0.1070` | `0.6931` |
| | **`+ KernelFix (diff_lock_4_1)`** | **`34.47`** (`+6.91`) | **`0.856`** (`-0.053`) | `0.404` (`+0.032`) | `0.4728` (`+3.46 pp`) | — | `0.7021` (`+3.54 pp`) | **`0.4992`** (`+39.22 pp`) | `0.6966` (`+0.35 pp`) |
| | `+ KernelFix (diff_lock_4_0s)` | `33.81` (`+6.25`) | `0.868` (`-0.042`) | `0.400` (`+0.028`) | **`0.4843`** (`+4.61 pp`) | — | **`0.8014`** (`+13.47 pp`) | `0.4058` (`+29.88 pp`) | **`0.6902`** (`-0.29 pp`) |
| **`test_cf`** | `V0 (VerbalTS-Qwen3)` | `22.66` | `0.926` | `0.350` | `0.4324` | `0.1680` | `0.6620` | `0.1080` | `0.6449` |
| | **`+ KernelFix (diff_lock_4_1)`** | **`33.78`** (`+11.12`) | **`0.838`** (`-0.088`) | `0.334` (`-0.016`) | **`0.5054`** (`+7.30 pp`) | `0.9800` (`+81.20 pp`) | `0.7880` (`+12.60 pp`) | **`0.6140`** (`+50.60 pp`) | **`0.6249`** (`-2.00 pp`) |
| | `+ KernelFix (diff_lock_4_0s)` | `32.93` (`+10.27`) | `0.842` (`-0.085`) | **`0.330`** (`-0.020`) | `0.5050` (`+7.26 pp`) | **`0.9840`** (`+81.60 pp`) | **`0.9040`** (`+24.20 pp`) | `0.5080` (`+40.00 pp`) | `0.6284` (`-1.65 pp`) |

#### Frozen `T2S-Qwen3` Host (Flow Matching / Rectified Flow DiT, `KernelFix 2x` + latent velocity feedback)

| Split | Method | `CTTP ↑` | `J-FTSD ↓` | `FID ↓` | `ACCR-All ↑` | `Extreme-Hit ↑` | `Sub-Comp ↑` | `Dbl-Recall ↑` | `ACF-MAE ↓` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `T2S (V0)` | `49.82` | `0.513` | `0.222` | `0.6600` | `0.2298` | `0.7090` | `0.3856` | `0.0629` |
| | `+ KernelFix 2x (no_fb)` | `55.74` (`+5.92`) | `0.428` (`-0.086`) | `0.191` (`-0.031`) | `0.6958` (`+3.58 pp`) | `0.5447` (`+31.49 pp`) | **`0.7821`** (`+7.31 pp`) | **`0.3910`** (`+0.53 pp`) | `0.0458` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`58.41`** (`+8.59`) | **`0.399`** (`-0.114`) | **`0.179`** (`-0.043`) | **`0.7228`** (`+6.28 pp`) | **`0.7660`** (`+53.62 pp`) | `0.7297` (`+2.07 pp`) | `0.3404` (`-4.52 pp`) | **`0.0256`** |
| **`test_extreme`** | `T2S (V0)` | `35.09` | `0.870` | `0.343` | `0.4713` | `0.2563` | **`0.7226`** | **`0.4776`** | `0.1053` |
| | `+ KernelFix 2x (no_fb)` | `46.82` (`+11.73`) | `0.779` (`-0.091`) | **`0.303`** (`-0.040`) | `0.5436` (`+7.24 pp`) | `0.5134` (`+25.71 pp`) | `0.6962` (`-2.64 pp`) | `0.4403` (`-3.73 pp`) | `0.0741` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`56.94`** (`+21.85`) | **`0.758`** (`-0.112`) | `0.313` (`-0.030`) | **`0.6222`** (`+15.10 pp`) | **`0.7183`** (`+46.20 pp`) | `0.6453` (`-7.74 pp`) | `0.3302` (`-14.74 pp`) | **`0.0331`** |
| **`test_morph_sub`** | `T2S (V0)` | `53.95` | `0.673` | `0.224` | `0.7236` | — | `0.7460` | `0.3565` | `0.0449` |
| | `+ KernelFix 2x (no_fb)` | `58.82` (`+4.87`) | `0.630` (`-0.043`) | `0.224` (`0.000`) | **`0.7491`** (`+2.55 pp`) | — | **`0.8245`** (`+7.85 pp`) | **`0.3939`** (`+3.74 pp`) | `0.0339` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`58.88`** (`+4.93`) | **`0.609`** (`-0.064`) | **`0.214`** (`-0.009`) | `0.7466` (`+2.30 pp`) | — | `0.7637` (`+1.77 pp`) | `0.3684` (`+1.19 pp`) | **`0.0255`** |
| **`test_cf`** | `T2S (V0)` | `55.72` | `0.733` | **`0.251`** | `0.7735` | `0.4680` | `0.8060` | **`0.5620`** | `0.0486` |
| | `+ KernelFix 2x (no_fb)` | `61.41` (`+5.69`) | **`0.705`** (`-0.028`) | `0.249` (`-0.002`) | `0.7941` (`+2.06 pp`) | `0.6120` (`+14.40 pp`) | **`0.9760`** (`+17.00 pp`) | `0.4320` (`-13.00 pp`) | `0.0383` |
| | **`+ KernelFix 2x (fb_1.0)`** | **`64.55`** (`+8.83`) | `0.706` (`-0.027`) | `0.262` (`+0.011`) | **`0.8117`** (`+3.83 pp`) | **`0.9200`** (`+45.20 pp`) | `0.9480` (`+14.20 pp`) | `0.2740` (`-28.80 pp`) | **`0.0251`** |

---

### 3. Extreme-Event Preservation Showcase (`Transportation` & `Synth-EX`)

![Extreme-event preservation and background restraint on real Transportation and Synth-EX](docs/assets/extreme_preservation.png)

*Same-seed (`seed=0`) rescue comparison for **`diff_lock_4_1`**: real `Transportation` (top row) lifts `Ext-Hit@0.097` (`0.85 → 0.87`), `Sev-Hit@0.16` (`0.75 → 0.77`), and `Seg-Acc` (`0.50 → 0.55`); updated `Synth-EX` with `KernelFix` (bottom row) restores both positive peaks and negative troughs (`Extreme-Hit 0.17 → 0.80`) while preserving sub-threshold compliance (`0.69 → 0.70`) and background trend.*

### 4. Real-World Benchmarks (`TCEP-Bench`)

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
