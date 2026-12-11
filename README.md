# Text-Conditioned Extreme Event Plugin (v2)

Plug-and-play **frequency-domain** extreme & local-morphology plugin for a **frozen** text-conditioned time-series generator (VerbalTS). The host stays frozen; the plugin \(\Pi_\psi\) injects a gated 2D complex-affine correction in STFT space, then ISTFT-writes back into the sampling trajectory.

This repository is the **v2 code + Synth-EX benchmark**. It replaces the earlier Scheme C CellAffine prototype that previously lived in this GitHub repo.

## Layout

```
src/synthex/          Synth-EX generator & CTTP / J-FTSD / ACCR evaluators
src/plugin/           text gate, STFT/ISTFT, SBD/SEE scheduler, affine injector Π_ψ
scripts/              dataset, kernels, train, eval, visualisation
data/synth-ex/        Synth-EX splits (arrays gitignored; meta.json tracked)
checkpoints/evaluators
outputs/              kernels, diag figures, eval JSON
```

| Path | Role |
|------|------|
| `src/synthex/generator.py` | Synth-EX generator and caption templates |
| `src/synthex/eval_models.py` | CTTP / J-FTSD / ACCR models |
| `src/plugin/text_parser.py` | text gate and segment parse |
| `src/plugin/stft_utils.py` | STFT / ISTFT |
| `src/plugin/scheduler.py` | SBD / SEE dynamic windows |
| `src/plugin/affine_learner.py` | 2D extreme affine injector \(\Pi_\psi\) |

## Not in this repo

- **VerbalTS host source** — set `VERBALTS_DIR` or use the default `D:\FINEGRAINED\ts-sae-control\project\vendor\VerbalTS`. `train_verbalts_host.py` and `train_plugin.py` import it.
- **Reference PDFs** — local `_e4gen_ref_github/papers` next to this project, not uploaded.
- **Weights / `.npy` / `.npz`** — gitignored. Rebuild with the scripts below. Eval JSON and diagnostic PNGs are tracked.

## Setup

```bash
pip install -r requirements.txt
# plus a local VerbalTS checkout; export VERBALTS_DIR if it is not the default path
```

Suggested run order:

```bash
python scripts/build_synthex.py
python scripts/build_spectral_kernels.py
python scripts/train_synthex_evaluators.py
python scripts/train_verbalts_host.py
python scripts/train_plugin.py
python scripts/eval_synthex.py
```

Visual checks: `vis_synthex_samples.py`, `check_synthex_stft_separation.py`, `vis_verbalts_v0.py`, `vis_plugin_vs_v0.py`, `vis_v31_rescue_cases.py`.

## Synth-EX splits

`train` / `val` / `test_id` / `test_extreme` / `test_morph_sub` / `test_cf`  
Length 128, three stages, dual thresholds \(\theta_{\mathrm{vis}}=0.45\), \(\theta_{\mathrm{ext}}=1.8\). See `data/synth-ex/meta.json`.

## Results

### 120-step host + Plugin V3 (latest)

Same frozen host, **120-step** DDIM. **V0** = host only (`outputs/verbalts_host/eval120_*.json`); **Plugin V3** = SBD/SEE + hard addressing + `t_lock` anti-pushback (`outputs/host120_plugin_v3/`). Bold = better of the two on that split.

| 测试集 | 版本 | CTTP ↑ | J-FTSD ↓ | ACCR-All ↑ | ACCR-Seg ↑ |
|--------|------|--------:|---------:|-----------:|-----------:|
| test_id | VerbalTS V0 (120-step) | 56.02 | 0.332 | 0.606 | 0.424 |
| test_id | + Plugin V3（SBD/SEE +硬寻址 + t_lock） | **62.39** | **0.271** | **0.654** | **0.499** |
| test_extreme | VerbalTS V0 (120-step) | 47.36 | 0.660 | 0.460 | 0.262 |
| test_extreme | + Plugin V3（SBD/SEE +硬寻址 + t_lock） | **53.29** | **0.607** | **0.511** | **0.360** |
| test_morph_sub | VerbalTS V0 (120-step) | 53.67 | 0.527 | 0.590 | 0.392 |
| test_morph_sub | + Plugin V3（SBD/SEE +硬寻址 + t_lock） | **62.61** | **0.468** | **0.674** | **0.502** |
| test_cf | VerbalTS V0 (120-step) | 57.03 | 0.573 | 0.670 | 0.551 |
| test_cf | + Plugin V3（SBD/SEE +硬寻址 + t_lock） | **61.93** | **0.530** | **0.724** | **0.633** |

| 测试集 | 版本 | Extreme-Hit ↑ | Sub-Compliance ↑ | Double-Peak-Recall ↑ | False-Trigger-Rate ↓ | FID ↓ |
|--------|------|-------------:|-----------------:|---------------------:|---------------------:|------:|
| test_id | VerbalTS V0 (120-step) | 0.221 | 0.553 | 0.152 | **0.357** | **0.066** |
| test_id | + Plugin V3 | **0.251** | **0.786** | **0.269** | 0.362 | 0.088 |
| test_extreme | VerbalTS V0 (120-step) | 0.281 | 0.543 | 0.241 | 0.632 | **0.161** |
| test_extreme | + Plugin V3 | **0.287** | **0.651** | **0.315** | **0.585** | 0.193 |
| test_morph_sub | VerbalTS V0 (120-step) | — | 0.525 | 0.136 | **0.420** | **0.085** |
| test_morph_sub | + Plugin V3 | — | **0.811** | **0.326** | 0.437 | 0.112 |
| test_cf | VerbalTS V0 (120-step) | **0.244** | 0.440 | 0.148 | 0.323 | **0.094** |
| test_cf | + Plugin V3 | 0.216 | **0.832** | **0.408** | **0.316** | 0.110 |

Plugin V3.1 rescue cases: frozen VerbalTS misses the captioned event in the pink window; gated STFT affine recovers it. Grey dashed = host, red = host + plugin, red dotted = \(\theta_{\mathrm{ext}}=1.8\).

![Plugin V3.1 six-panel rescue cases](outputs/synthex_diag/v31_rescue_cases.png)

### 50-step host + Plugin V1 / V2

Frozen VerbalTS host on Synth-EX, **50-step** DDIM. **V0** = host only; **Plugin V1** = fixed window + soft addressing; **Plugin V2** = SBD/SEE + hard addressing. Bold = best of the three on that split (CTTP / ACCR higher better; J-FTSD lower better). Source JSON: `outputs/verbalts_host/`, `outputs/verbalts_plus_plugin/`, `outputs/verbalts_plus_plugin_v2/`.

| 测试集 | 版本 | CTTP ↑ | J-FTSD ↓ | ACCR-All ↑ | ACCR-Seg ↑ |
|--------|------|--------:|---------:|-----------:|-----------:|
| test_id | VerbalTS V0 | 33.11 | 0.765 | 0.390 | 0.203 |
| test_id | + Plugin V1（固定窗+软寻址） | **41.39** | **0.650** | 0.444 | 0.286 |
| test_id | + Plugin V2（SBD/SEE +硬寻址） | 41.31 | **0.650** | **0.446** | **0.294** |
| test_extreme | VerbalTS V0 | 32.49 | 1.104 | 0.344 | 0.150 |
| test_extreme | + Plugin V1 | 39.55 | **0.987** | 0.399 | **0.242** |
| test_extreme | + Plugin V2（SBD/SEE +硬寻址） | **39.67** | 0.998 | **0.404** | 0.233 |
| test_morph_sub | VerbalTS V0 | 25.82 | 0.899 | 0.405 | 0.173 |
| test_morph_sub | + Plugin V1 | 35.18 | 0.811 | 0.469 | 0.291 |
| test_morph_sub | + Plugin V2（SBD/SEE +硬寻址） | **36.17** | **0.806** | **0.475** | **0.299** |
| test_cf | VerbalTS V0 | 23.33 | 0.911 | 0.393 | 0.226 |
| test_cf | + Plugin V1 | 29.04 | 0.845 | 0.445 | 0.339 |
| test_cf | + Plugin V2（SBD/SEE +硬寻址） | **29.93** | **0.839** | **0.452** | **0.353** |

Event-level and FID (same JSON). Extreme-Hit is undefined on `test_morph_sub` (no extreme events).

| 测试集 | 版本 | Extreme-Hit ↑ | Sub-Compliance ↑ | Double-Peak-Recall ↑ | False-Trigger-Rate ↓ | FID ↓ |
|--------|------|-------------:|-----------------:|---------------------:|---------------------:|------:|
| test_id | VerbalTS V0 | 0.396 | 0.697 | 0.176 | 0.783 | 0.392 |
| test_id | + Plugin V1 | 0.413 | **0.857** | 0.348 | **0.776** | **0.356** |
| test_id | + Plugin V2 | **0.464** | 0.840 | **0.375** | 0.776 | 0.356 |
| test_extreme | VerbalTS V0 | 0.378 | 0.591 | 0.179 | 0.913 | 0.545 |
| test_extreme | + Plugin V1 | 0.421 | **0.719** | 0.379 | **0.907** | **0.508** |
| test_extreme | + Plugin V2 | **0.493** | 0.679 | **0.384** | 0.908 | 0.510 |
| test_morph_sub | VerbalTS V0 | — | 0.737 | 0.131 | **0.805** | 0.372 |
| test_morph_sub | + Plugin V1 | — | 0.869 | 0.372 | **0.805** | **0.356** |
| test_morph_sub | + Plugin V2 | — | **0.888** | **0.406** | 0.810 | 0.362 |
| test_cf | VerbalTS V0 | 0.332 | 0.738 | 0.144 | 0.759 | 0.341 |
| test_cf | + Plugin V1 | 0.336 | **0.906** | 0.556 | 0.743 | **0.313** |
| test_cf | + Plugin V2 | **0.432** | 0.898 | **0.596** | **0.740** | 0.314 |

## License

MIT. Third-party papers, VerbalTS, and E4GEN remain under their own terms.
