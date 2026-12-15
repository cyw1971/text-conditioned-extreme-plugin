# Outputs

Summary JSONs, tables, and diagnostic plots. Large model checkpoints (`.pt`) are kept locally and ignored by git.

## Active Results (`TCEP-Bench v1.0` & `KernelFix`)
| Directory | Contents |
| :--- | :--- |
| `tcep_bench_v1/` | Main three-axis & diagnostic results (`results.json`, `real_results.json`) |
| `synthex_unified_both/` | Unified `KernelFix` runs on `VerbalTS-Qwen3` and `T2S-Qwen3` (`Synth-EX`) |
| `t2s_kfix_2x/`, `t2s_zt_feedback/` | `T2S-Qwen3` `2x` endpoint cache & latent velocity feedback results |
| `traffic18k_kfix/` | `Traffic-18k` (`Caltrans PeMS`) `VerbalTS-Qwen3` + `KernelFix` val/test results |
| `precip_val_tune/` | `Precipitation (16k)` validation-tuned results |
| `real_kernel_fix_v1/` | Real-world window-aligned `KernelFix` evaluation |
| `spectral_kernels/`, `trace_kernels/`, `transport_kernels/` | `k-Shape -> STFT` complex prototype summaries |
| `intro_evidence/` | Spike-smoothing motivation figure & stats |

Other subdirectories hold earlier `V1–V3.1` host evaluations, intermediate ablations, and legacy figures retained in place to match local checkpoint paths.
