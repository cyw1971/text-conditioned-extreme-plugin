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
