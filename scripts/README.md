# Scripts

Active pipeline scripts are kept at the top level of `scripts/` so sibling imports work directly from the repository root (`python scripts/<name>.py`). Superseded `V1–V3.1` experiments, sweeps, and baseline scripts live in [`archive/`](archive/).

## 1. Data & Token Cache
| Script | Purpose |
| :--- | :--- |
| `build_synthex.py` | Generate `Synth-EX` dataset (`test_id`, `test_extreme`, `test_morph_sub`, `test_cf`) |
| `cache_qwen_tokens.py` | Precompute frozen Qwen3 text token caches for hosts and plugin |
| `prepare_traffic_18k.py` | Build `Traffic-18k` from Caltrans SF Bay Area `traffic.csv` |
| `prepare_trace_precip.py` | Prepare `Precipitation (16k)` split |
| `prepare_e4gen_transport.py` | Prepare `Transportation` split |
| `check_synthex_stft_separation.py` | Sanity-check low-freq (`f <= 1`) vs. event (`f >= 2`) STFT energy separation |

## 2. Spectral Prototype Kernels
| Script | Purpose |
| :--- | :--- |
| `build_spectral_kernels.py` | Build `k-Shape -> STFT` complex prototype banks |
| `compare_kernel_methods.py` | Compare kernel extraction / alignment methods |

## 3. Hosts, Evaluators & Plugin Training
| Script | Purpose |
| :--- | :--- |
| `train_synthex_evaluators.py` | Train `CTTP`, `J-FTSD`, and `AttrEval` evaluators on `Synth-EX` |
| `train_verbalts_qwen_host.py` | Train frozen `VerbalTS-Qwen3` (Diffusion) host on `Synth-EX` |
| `train_t2s_synthex.py` | Train frozen `T2S-Qwen3` (`LA-VAE` + Flow Matching) host on `Synth-EX` |
| `train_lsih_kernel_fix.py` | Train `KernelFix` plugin (`VerbalTS-Qwen3` / `Synth-EX`) |
| `train_t2s_kfix_2x.py` | Train `T2S-Qwen3` `2x` endpoint-cache `KernelFix` plugin |
| `train_real_kfix_v1.py` | Train real-dataset `KernelFix` plugins |
| `run_traffic18k_pipeline.py` | End-to-end `Traffic-18k` host, kernels, `KernelFix` plugin & val sweep |
| `tune_precip_val.py` | Validation-set sweep for `Precipitation (16k)` |
| `train_verbalts_host.py`, `train_plugin.py`, `train_plugin_qwen_host.py`, `train_plugin_t2s_host.py` | Core host/plugin configs and shared helper utilities |

## 4. Evaluation (`TCEP-Bench v1.0`)
| Script | Purpose |
| :--- | :--- |
| `eval_tcep_bench_v1.py` | Unified three-axis `TCEP-Bench v1.0` + `Synth-EX` diagnostic evaluator |
| `run_synthex_unified_both.py` | Run both frozen hosts (`VerbalTS-Qwen3` & `T2S-Qwen3`) on all 4 `Synth-EX` splits |
| `run_real_tcep_v1.py` | Run `TCEP-Bench v1.0` on real-world benchmarks |
| `test_t2s_zt_feedback.py` | Evaluate `T2S` latent velocity feedback (`no_fb` vs. `fb_1.0`) |
| `eval_intensity_blending.py` | Shared intensity-blending & sampling helper |
| `eval_synthex.py` | Shared `CTTP`, `J-FTSD`, and `ACCR` metric utilities |

## 5. Visualization
| Script | Purpose |
| :--- | :--- |
| `plot_intro_smoothing_evidence.py` | Generate `fig1_spike_smoothing.png` (2×2 topology curves) |
| `make_showcase_figures.py` | Generate kernel composition and extreme-preservation showcase figures |
| `vis_synthex_samples.py` | Quick waveform inspection for `Synth-EX` |
