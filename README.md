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

On `Synth-EX test_extreme` (`N=1000`), native **T2S (Flow Matching)** retains only **`0.43×`** of ground-truth high-frequency energy (`f ≥ 2`) and **`0.77×`** max slope; **SpecEX** restores both to **`0.97×` / `1.01×`**.

![Introduction spike-smoothing evidence](outputs/intro_evidence/fig1_spike_smoothing.png)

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

### 2. `Synth-EX` — Cross-Paradigm Hosts (`V3.1`, `k-Shape → STFT`)

#### Frozen `VerbalTS-Qwen3` Host (Diffusion)

| Split | Method | `CTTP ↑` | `J-FTSD ↓` | `FID ↓` | `ACCR-All ↑` | `Extreme-Hit ↑` | `Sub-Comp ↑` | `Dbl-Recall ↑` | `FTR ↓` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `V0 (VerbalTS-Qwen3)` | `38.68` | `0.627` | `0.273` | `0.4574` | `0.2766` | `0.6979` | `0.1330` | `0.6322` |
| | `V3.1 (t_lock=4)` | `42.14` (`+3.46`) | `0.646` (`+0.019`) | `0.353` (`+0.080`) | `0.4975` (`+4.01 pp`) | **`0.9660`** (`+68.94 pp`) | `0.6841` (`-1.38 pp`) | `0.3883` (`+25.53 pp`) | **`0.6152`** (`-1.70 pp`) |
| | `V3.1 (smooth_out)` | `44.26` (`+5.58`) | `0.571` (`-0.056`) | `0.271` (`-0.002`) | `0.5064` (`+4.90 pp`) | `0.7660` (`+48.94 pp`) | **`0.8290`** (`+13.11 pp`) | `0.2580` (`+12.50 pp`) | `0.6231` (`-0.91 pp`) |
| | **`V3.1 (smooth_out) + PosRefine`** | **`45.61`** (`+6.93`) | **`0.533`** (`-0.094`) | **`0.250`** (`-0.023`) | **`0.5138`** (`+5.64 pp`) | `0.4894` (`+21.28 pp`) | `0.8207` (`+12.28 pp`) | **`0.4202`** (`+28.72 pp`) | `0.6237` (`-0.85 pp`) |
| **`test_extreme`** | `V0 (VerbalTS-Qwen3)` | `34.88` | `0.912` | **`0.364`** | `0.3820` | `0.2878` | `0.6377` | `0.1698` | `0.7849` |
| | `V3.1 (t_lock=4)` | `40.19` (`+5.31`) | `1.178` (`+0.266`) | `0.693` (`+0.329`) | `0.5030` (`+12.10 pp`) | **`0.9662`** (`+67.84 pp`) | `0.5189` (`-11.88 pp`) | **`0.5784`** (`+40.86 pp`) | **`0.7438`** (`-4.11 pp`) |
| | `V3.1 (smooth_out)` | **`44.81`** (`+9.93`) | `0.941` (`+0.029`) | `0.445` (`+0.081`) | **`0.5061`** (`+12.41 pp`) | `0.8173` (`+52.95 pp`) | `0.7453` (`+10.76 pp`) | `0.3116` (`+14.18 pp`) | `0.7746` (`-1.03 pp`) |
| | **`V3.1 (smooth_out) + PosRefine`** | `41.50` (`+6.62`) | **`0.872`** (`-0.040`) | `0.391` (`+0.027`) | `0.4734` (`+9.14 pp`) | `0.5288` (`+24.10 pp`) | **`0.8094`** (`+17.17 pp`) | `0.3694` (`+19.96 pp`) | `0.7849` (`0.00 pp`) |

#### Frozen `T2S` Host (Flow Matching / Rectified Flow DiT)

| Split | Method | `CTTP ↑` | `J-FTSD ↓` | `ACCR-All ↑` | `Extreme-Hit ↑` | `Sub-Comp ↑` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`test_id`** | `T2S (V0)` | `51.33` | `0.504` | `0.6630` | `0.2936` | `0.7614` |
| | `T2S + V3.1 (t_lock=2)` | `55.42` (`+4.09`) | `0.498` (`-0.006`) | `0.7076` (`+4.46 pp`) | **`0.9362`** (`+64.26 pp`) | `0.9021` (`+14.07 pp`) |
| | **`T2S + V3.1 (t_lock=2) + PosRefine`** | **`59.02`** (`+7.69`) | **`0.421`** (`-0.083`) | **`0.7258`** (`+6.28 pp`) | `0.8298` (`+53.62 pp`) | **`0.9517`** (`+19.03 pp`) |
| **`test_extreme`** | `T2S (V0)` | `38.87` | `0.897` | `0.4701` | `0.3131` | `0.7340` |
| | `T2S + V3.1 (t_lock=2)` | `47.51` (`+8.64`) | `1.021` (`+0.124`) | **`0.5879`** (`+11.78 pp`) | **`0.9432`** (`+63.01 pp`) | `0.7340` (`0.00 pp`) |
| | **`T2S + V3.1 (t_lock=2) + PosRefine`** | **`47.89`** (`+9.02`) | **`0.936`** (`+0.039`) | `0.5770` (`+10.69 pp`) | `0.8450` (`+53.19 pp`) | **`0.8792`** (`+14.52 pp`) |
| **`test_morph_sub`** | `T2S (V0)` | `55.70` | `0.669` | `0.7349` | — | `0.7898` |
| | **`T2S + V3.1 (t_lock=2)`** | **`61.96`** (`+6.26`) | **`0.668`** (`-0.001`) | **`0.7871`** (`+5.22 pp`) | — | **`0.9584`** (`+16.86 pp`) |
| **`test_cf`** | `T2S (V0)` | `57.25` | `0.724` | `0.7818` | `0.4440` | `0.8840` |
| | **`T2S + V3.1 (t_lock=2)`** | **`60.07`** (`+2.82`) | **`0.698`** (`-0.026`) | **`0.8174`** (`+3.56 pp`) | **`0.9800`** (`+53.60 pp`) | **`0.9860`** (`+10.20 pp`) |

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
