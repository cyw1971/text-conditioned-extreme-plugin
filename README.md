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

Visual checks: `vis_synthex_samples.py`, `check_synthex_stft_separation.py`, `vis_verbalts_v0.py`, `vis_plugin_vs_v0.py`.

## Synth-EX splits

`train` / `val` / `test_id` / `test_extreme` / `test_morph_sub` / `test_cf`  
Length 128, three stages, dual thresholds \(\theta_{\mathrm{vis}}=0.45\), \(\theta_{\mathrm{ext}}=1.8\). See `data/synth-ex/meta.json`.

## License

MIT. Third-party papers, VerbalTS, and E4GEN remain under their own terms.
