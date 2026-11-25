# Glossary and decisions

## Terms

| Name | Meaning |
|------|---------|
| \(E_{\mathrm{txt}}\) | Custom text extreme slots |
| \(E_{\mathrm{data}}\) | Data extreme semantics adapted from E4GEN EES |
| EES | Location / Intensity / Shape |
| \(P^\star_{\mathrm{STFT}}\) | Spectral prototype from the same STFT as the plugin |
| CellAffine | Per-cell real scale \(\alpha\) and complex shift \(\beta\) |
| \(g_{\mathrm{txt}}\) | Whether the plugin is allowed by the caption |
| \(g_{\mathrm{time}}\) / SBD / SEE | Diffusion-step spectral schedule |
| Binder \(R_\psi\) | Library entry \(\to \Delta\alpha,\Delta\beta\) |
| TExA | Suggested name for a text-extreme slot alignment score |
| ContSG / ConTSG-Bench | Conditional time-series generation benchmarks |
| TADiff | Text-attribution counterfactual forecasting |
| TICT | SAE + dynamic steering toolkit |
| DCT-NIS | E4GEN train/sample protocol for the online semantic predictor (not used here) |

## Decisions locked in discussion

1. Library + schedule + frequency affine; not full E4GEN ControlNet.
2. True plugin on text-conditioned hosts, not an unconditional extreme generator.
3. Dual semantics; \(P^\star\) from \(E_{\mathrm{data}}\) segments.
4. No EVT block maxima as main story.
5. SBD / SEE instead of BD / OES.
6. 561 cells are addresses, not SAE codes; borrow TICT’s window/gate only.
7. Conflicts use priority; library alignment \(\neq\) conflict resolution.
8. \(g_{\mathrm{txt}}\) protects non-extreme captions.
9. Contributions = dual library, conflict governance, selective step intervention.
10. Tasks = three observations, interpretability, synthetic + frozen VerbalTS (P0/P1 first).
11. Split ContSG vs extreme metrics; TADiff as a later host / metric source.
12. STFT affine is the how, not a fourth contribution.

## Suggested next implementations (not in this snapshot)

1. Observation II spectral trajectories (dump \(\hat x_0\) while denoising).
2. Observation I VerbalTS synthetic baseline table.
3. `build_ees` + `build_pstft` + P0 analytic map on frozen VerbalTS.
4. Four-panel interpretability figures + wrong-library / no-gate ablations.
5. Only then P2 (train binder only).

## Pointers

- E4GEN: https://arxiv.org/abs/2606.01634
- E4GEN code: https://github.com/LinJiang18/E4GEN
- TADiff: https://seqml.github.io/TADiff/
- VerbalTS: ICML 2025 / seqml
- ConTSG-Bench: arXiv 2603.04767
