# Version History (`V1` -> Current)

Core changes and rationale for each iteration.

## `V1` - Fixed window + soft addressing
- Frozen-host STFT editing on `x0_hat` (low-freq `f=0, 1` kept fixed), fixed diffusion step window, `STFT-KMeans` kernel bank, and soft `softmax` stamping.
- Validates plug-and-play frequency-domain control without retraining the host.

## `V2` - `SBD/SEE` gating + hard addressing
- Replaced the fixed step window with spectral-band deviation/energy (`SBD/SEE`) gating and switched inference-time frame selection to 1-hot `argmax`.
- Reduces early-step background drift and prevents cross-frame peak smearing.

## `V3` - Anti-pushback lock (`t_lock`) + peak prominence loss
- Added `l_ext_peak` loss and short-window locking (`step <= t_lock`) inside the event mask.
- Stops the frozen host from flattening injected spikes during the final denoising steps.

## `V3.1` - Pretrained text adapter + cross-paradigm validation
- Connected frozen `Qwen3-Embedding-0.6B` with a lightweight MLP adapter; validated across Diffusion (`VerbalTS`), Flow Matching (`T2S`), and real heavy-tailed datasets (`Transportation`, `Precipitation`).
- Confirms extreme smoothing is shared across both paradigms and the plugin transfers without host retraining.

## `V3.1` - `k-Shape (SBD) -> STFT` kernel bank
- Replaced default complex `STFT-KMeans` with time-domain `k-Shape` shift-aligned centroids transformed to STFT (legacy `--method stft_kmeans` retained behind a switch).
- Avoids phase cancellation under sub-frame jitter (`4.28x` peak retention).

## `V3.1` - Output-side smooth handover (`smooth_out`)
- Blends `x0_plugin` with `x0_prev` at the output using the remaining noise ratio (`1 - alpha_bar_t` for Diffusion, `1 - t_rf` for Flow Matching) while keeping the plugin input as fresh `x0_hat`.
- Avoids input-side compounding overshoot and preserves autocorrelation (`ACF-MAE`).

## `V3.1` - Intra-segment refinement (`PosRefine`)
- Added optional `use_pos_refine` (`+16` params) feeding host high-frequency energy and low-frequency slope cues into the frame scorer with explicit anchor supervision (`l_pos`).
- Improves `CTTP`, `J-FTSD`, `ACCR-All`, and `Sub-Comp` with a conservative trade-off on `Extreme-Hit`.

## `V4` - Unified single-stage `LSIH-Seg3` + `thresh_0.35` + `spec_tlock4`
- Replaced brittle regex parsing with a lightweight waveform-supervised cross-attention head (`LSIH-Seg3`, `<40K` params), trained in one unweighted end-to-end stage on pure text (no `x0_hat` shortcut leakage).
- Added inference-time `thresh_0.35` de-dilution (stops `p_none` from shrinking `g_ext`) and band-decoupled handover `spec_tlock4` (keeps `f <= 1` always fresh from host background, protects only `f >= 2`).
- Improves `Transportation` (3-seed mean: `CTTP +1.80`, `J-FTSD -0.004`, `ACCR-All +1.28 pp`, `Extreme-Hit +9.92 pp`, `Seg-Acc +0.75 pp`), `Synth-EX`, and holds up on unaugmented `Precip-Pure` (`Extreme-Hit +6.28 pp`, `CTTP +0.29`).

## `V4.1` - `Synth-EX` topology refresh (`slow_fall_drop`), `KernelFix`, and `diff_lock_4_1`
- Replaced quasi-DC `flat_plateau` (`96.7%` energy in `f <= 1`, only `3.3%` in `f >= 2`) in `Synth-EX` with `slow_fall_drop` (slow-rise fast-fall double-exponential mirror of `skewed_surge`, `18.8%` energy in `f >= 2`, `mean ISTFT-STFT energy retention = 0.8215`). Kept backwards-compatible alias `TOPO_PLATEAU = TOPO_SLOW_FALL = 4`.
- Rebuilt `Synth-EX`, recomputed `Qwen3-Embedding-0.6B` token caches, retrained evaluators (`AttrEval` val recovery: `dir=1.0000`, `cyc=0.9960`, `seg_topo=0.9987`, `seg_reg=1.0000`), and retrained both frozen hosts (`VerbalTS-Qwen3` and `T2S-Qwen3`).
- Switched `VerbalTS` DDIM sampling to the official default `is_determin=False` (`train_verbalts_qwen_host.py`, `eval_intensity_blending.py`), eliminating rare deterministic-ODE divergence spikes (`0/4000` samples exceeding `|x| > 10`).
- Added `KernelFix` (post-mix unit-peak renormalization + explicit topology-group cross-entropy `l_topo`) paired with band-decoupled `diff_lock_4_1` / `diff_lock_4_0s`: on updated `Synth-EX` (`test_id`, `seed=0`), `VerbalTS + KernelFix + diff_lock_4_1` lifts `CTTP +6.18`, `J-FTSD -0.053`, `ACCR-All +4.21 pp`, `Extreme-Hit +62.98 pp` (`0.1702 -> 0.8000`), `Sub-Comp +1.66 pp`, and `Double-Peak-Recall +39.63 pp` (`0.1170 -> 0.5133`).
- Added latent velocity feedback `v_eff = (E(x0_tilde) - z_t) / (1 - t_rf)` and `2x` endpoint caching (`40k` pairs, `l_topo=0.1251`) for Flow Matching (`T2S-Qwen3`): on updated `Synth-EX` (`seed=0`), `T2S + KernelFix 2x (fb_1.0)` lifts `test_id` (`CTTP +8.59`, `J-FTSD -0.114`, `FID -0.043`, `ACCR-All +6.28 pp`, `Extreme-Hit +53.62 pp`, `ACF-MAE 0.0629 -> 0.0256`) and `test_extreme` (`CTTP +21.85`, `ACCR-All +15.10 pp`, `Extreme-Hit +46.20 pp`, `ACF-MAE 0.1053 -> 0.0331`).
- Finalized **`TCEP-Bench v1.0`** (`scripts/eval_tcep_bench_v1.py`): three universal axes (`Axis I Intrinsic`: `ACF-MAE`, `FID`; `Axis II Extrinsic`: `ExtW`, `SubW`, `Delta-Sev`, `Seg-Acc`, `Amp-MAE`; `Axis III Joint Alignment`: `CTTP`, `J-FTSD`, `ACCR-All`) plus a metadata-grounded `Synth-EX` Diagnostic Suite (`Topo-Macro-F1`, `Polarity-Acc`, `Asymmetry-Acc`, `CF-Mono`, `CF-Bg-Var`). Retired isolated `Double-Peak-Recall`, confounded `FTR`, and `POT-Tail-W1` from the main tables.
- Added **`Traffic-18k`** (public Caltrans SF Bay Area `traffic.csv`, `18,000 / 1,500 / 1,000` non-overlapping timeline split, stratified `70.0%` extreme rate at threshold `0.097`) with a `VerbalTS-Qwen3` host. Val-only tuning independently selected `lock=(2, 1), temp_k=1.0` on both `Precipitation (16k)` (`ACCR +1.81 pp`, `Seg-Acc +5.7 pp`, `CTTP +1.49`, `ExtW +2.2 pp`) and `Traffic-18k` (`9/10` metrics improved: `ACF-MAE 0.0409 -> 0.0318`, `CTTP +4.20`, `J-FTSD -0.034`, `ACCR +3.05 pp`, `Seg-Acc +3.4 pp`, `ExtW +1.1 pp`, `SubW 1.000`).
