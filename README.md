# Text-Conditioned Extreme Event Plugin

A **plug-in** for text-conditioned time-series generators: keep the rare peaks, drops, and event shapes that a caption asks for, without retraining the host model.

This repository records the current research design and a working **STFT cell-affine** control surface (Scheme C). It is **not** a fork of [E4GEN](https://arxiv.org/abs/2606.01634). E4GEN is an unconditional, end-to-end extreme generator; this project is a **text-conditioned, host-frozen plugin**.

---

## Why this exists

Text-to-series models (e.g. VerbalTS) can follow a caption at a coarse level (“there is a peak early on”) while still **smoothing away** the event: height, duration, number of peaks, or unusual order. Overall scores such as FID can look fine; the **event** does not.

E4GEN shows that extremes are better treated as **events** (contiguous threshold exceedances) than as isolated outliers. We keep that idea, then change the job:

| | E4GEN | This plugin |
|--|-------|-------------|
| Setting | Unconditional generation | **Text-conditioned** generation |
| Integration | Train an Extreme Control Net inside the model | **External plugin** (host may stay frozen) |
| What to control | Online semantic predictor + DCT-NIS | **Offline dual library** (text slots + data events + STFT prototypes) |
| When to control | Time-domain BD / OES | **Spectral** SBD / SEE + a text gate |
| How to control | Hidden residual ControlNet | **STFT cell affine** \((\Delta\alpha, \Delta\beta)\), then inverse STFT |

The plugin should **preserve / amplify the extreme morphology named by the text** during sampling, without hurting caption adherence. It does **not** “teach” a frozen host a new distribution.

---

## Three contributions (research line)

1. **Dual library (what).** Offline entries \((E_{\mathrm{txt}}, E_{\mathrm{data}}, P^\star_{\mathrm{STFT}})\). Text slots are user-defined extreme semantics; data semantics adapt E4GEN-style EES (location / intensity / shape); \(P^\star\) is the STFT of the same event segment, not another network head.
2. **Conflict governance (who decides).** Text owns on/off, segment, count, and order. Data owns shape and spectral prototype. On hard conflict, **text wins** and the prototype is clipped, re-bucketed, or down-weighted.
3. **Selective diffusion-step intervention (when × whether).** Gate \(g = g_{\mathrm{txt}}\cdot g_{\mathrm{time}}\). Affine control runs only on selected steps, so the trend/season skeleton is not wrecked and non-extreme captions are not forced into spikes.

The STFT affine map is the **control surface** (method), not a fourth parallel claim.

```
caption + x_t
    → scheduler (SBD, SEE) → g_time
    → text gate             → g_txt
    → retrieve dual-library entry
    → binder → Δα, Δβ
    → Y = (α0 + gΔα) ⊙ S + (β0 + gΔβ)
    → ISTFT → write back x_t → host denoise step
```

---

## Repo layout

```
docs/           research notes (problem, architecture, scheduler, glossary)
src/ours/       Scheme C prototype (STFT cell affine + dual-branch denoiser)
scripts/        training / visualisation helpers for the control surface
```

Start here:

- [docs/01-problem-and-e4gen.md](docs/01-problem-and-e4gen.md) — problem and contrast with E4GEN
- [docs/02-observations.md](docs/02-observations.md) — three observations
- [docs/03-architecture.md](docs/03-architecture.md) — plugin modules and \(P^\star\)
- [docs/04-contributions.md](docs/04-contributions.md) — C1 / C2 / C3
- [docs/05-scheduler-and-conflict.md](docs/05-scheduler-and-conflict.md) — SBD / SEE and priority rules
- [docs/06-glossary.md](docs/06-glossary.md)
- [docs/scheme_c.md](docs/scheme_c.md) — STFT affine prototype already in code

Related earlier codebase: [`wavelet-condition-control`](https://github.com/cyw1971/wavelet-condition-control) (frequency-controllable generation experiments).

---

## Status

- **Written:** problem framing, dual-library design, conflict rules, spectral schedule, Scheme C affine prototype.
- **Not in this repo yet:** full retriever, binder \(R_\psi\), VerbalTS zero-shot hook (P0/P1), and event-level metrics tables.
- **Out of scope here:** E4GEN training code, large checkpoints, HPC account paths.

Prototype extras (`requirements.txt`): `numpy`, `scipy`, `torch`, `matplotlib`. Training scripts expect a local VerbalTS / Synth-U data layout; they are snapshots of the control-surface work, not a one-click paper reproduction.

---

## Related work (pointers)

- E4GEN: https://arxiv.org/abs/2606.01634
- VerbalTS / ConTSG-Bench (text-conditioned time series)
- TICT (plugin steering; we borrow *window + gate*, not SAE features on 561 STFT cells)
- TADiff (text-attribution counterfactual forecasting; future host / metric inspiration)

---

## License

MIT. Third-party papers and datasets remain under their own terms.
