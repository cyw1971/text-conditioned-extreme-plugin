# Problem and contrast with E4GEN

## Goal

Build a **plugin** that helps text-conditioned time-series generators keep **extreme events** (peaks, drops, contiguous exceedances) specified by the caption.

We do **not** retrain an end-to-end extreme ControlNet. Control happens during sampling: schedule a window, look up an extreme library, apply a **frequency-domain affine** on the STFT lattice, invert back to time, then let the host take the next denoise step.

## Dual semantics (not unconditional extremes)

- \(E_{\mathrm{txt}}\): text extreme slots you can define (whether there is an extreme, which segment, polarity, relative height, count/order, optional shape token).
- \(E_{\mathrm{data}}\): data extreme semantics adapted from E4GEN EES (location, intensity, shape), plus a pointer to a spectral prototype \(P^\star_{\mathrm{STFT}}\).

The plugin is attached to **text-conditioned** hosts (VerbalTS, ConTSG-style models, later TADiff). It is not another unconditional extreme generator.

## Contrast

| | E4GEN | This project |
|--|-------|----------------|
| Conditioning | Unconditional | **Text** (structured or free-form) |
| Integration | Extreme Control Net inside the backbone | **External plugin**; host may be frozen |
| Extreme definition | Event-level EES (maximal contiguous exceedance of a domain threshold \(\theta\)) | \(E_{\mathrm{txt}}\) + adapted \(E_{\mathrm{data}}\) + \(P^\star_{\mathrm{STFT}}\) |
| When | BD / OES \(\to t_{\mathrm{CA}}\) | **SBD / SEE** (spectral) + \(g_{\mathrm{txt}}\) |
| What | Online SDSP \(\to\) EES (needs DCT-NIS) | **Offline retrieve** (no online EES head) |
| How | Hidden gated residual | **STFT CellAffine** \(\Delta\alpha,\Delta\beta\) |
| Tension | Overall fidelity vs extremes | **Caption adherence vs extreme fidelity** |

## Wording we use (and avoid)

- Frozen host: the plugin **preserves / amplifies** text-specified extreme morphology at sample time. It does not “make the model learn extremes.”
- If “extreme” only means “the peak mentioned in the caption,” the claim collapses into ContSG **condition adherence**. Extra value must come from: activating only the extreme subset; reporting EES-match / prototype distance; optional rare / OOD / counterfactual shocks.

## Explicit non-goals

- Do not treat 561 STFT cells as TICT SAE latents.
- Do not use EVT block maxima / GEV as the main definition or loss.
- Do not copy E4GEN BD/OES formulas; keep the *when* structure, switch to spectral criteria.
- Do not call Scheme C (affine built into a denoiser) and a pure VerbalTS hook the same “plugin” (two deployments).
- Do not train a huge symmetric dual-tower; first version is **slot constraints + domain spectral prototypes**, with priority on conflict.
