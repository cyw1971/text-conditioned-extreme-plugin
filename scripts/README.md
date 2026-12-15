# Scripts

Organized into stage-based subfolders (`python scripts/<stage>/<name>.py`). Superseded `V1–V3.1` iterations, sweeps, and baseline scripts live in [`archive/`](archive/).

- **`data/`** — Dataset generation & token caches: `build_synthex.py`, `cache_qwen_tokens.py`, `prepare_traffic_18k.py`, `prepare_trace_precip.py`, `prepare_e4gen_transport.py`, `check_synthex_stft_separation.py`
- **`kernels/`** — Offline `k-Shape -> STFT` complex prototype banks: `build_spectral_kernels.py`, `compare_kernel_methods.py`
- **`train/`** — Evaluators, frozen hosts & `KernelFix` plugins: `train_synthex_evaluators.py`, `train_verbalts_qwen_host.py`, `train_t2s_synthex.py`, `train_lsih_kernel_fix.py`, `train_t2s_kfix_2x.py`, `train_real_kfix_v1.py`, `run_traffic18k_pipeline.py`, `tune_precip_val.py`, plus shared configs/helpers (`train_verbalts_host.py`, `train_plugin.py`, `train_plugin_qwen_host.py`, `train_plugin_t2s_host.py`)
- **`eval/`** — `TCEP-Bench v1.0` & cross-paradigm evaluations: `eval_tcep_bench_v1.py`, `run_synthex_unified_both.py`, `run_real_tcep_v1.py`, `test_t2s_zt_feedback.py`, `eval_intensity_blending.py`, `eval_synthex.py`
- **`vis/`** — Figures & waveform diagnostics: `plot_intro_smoothing_evidence.py`, `make_showcase_figures.py`, `vis_synthex_samples.py`
- **`archive/`** — Earlier `V1–V3.1` experiments, sweeps, and baseline comparisons
