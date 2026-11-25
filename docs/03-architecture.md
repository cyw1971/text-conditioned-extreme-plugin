# Plugin architecture and \(P^\star_{\mathrm{STFT}}\)

## Where \(P^\star\) comes from

**Not** a second network. For each extreme interval labelled in \(E_{\mathrm{data}}\), run the **same** STFT as the plugin (`n_fft`, hop, window), slice event frames \(\times\) event band, optionally cluster, and store a template.

```
x → contiguous exceedance → E_data = {L, I, S} (+ STFT frame index)
  → S = STFT(x)
  → event-frame × band slice → S^{(m)}
  → align, mean/median → P*_cluster  (or keep per-sample S^{(m)})
```

| Question | Answer |
|----------|--------|
| When computed | Offline |
| Relation to \(E_{\mathrm{data}}\) | Symbolic event vs spectral instance of the **same** event |
| Why needed | Binder must regress on the lattice; L/I/S alone do not give \(\Delta\alpha,\Delta\beta\) |
| Phase (v1) | Magnitude \(\lvert P^\star\rvert\); phase can follow \(\beta\) / host denoising |
| Several events | Paste local blocks on an \(F\times T\) canvas; uncovered cells = 0 |

## Library contents

### \(E_{\mathrm{txt}}\) (text extreme slots)

Only the **extreme subset** of the caption (avoid duplicating full ContSG): e.g. `has_extreme`, `segment`, `polarity`, `rel_height`, `n_events` / `order`, optional `shape_token`.

### \(E_{\mathrm{data}}\) (adapted EES)

| Field | Adaptation |
|-------|------------|
| L | start–end + STFT frames \((\tau'_s,\tau'_e)\) |
| I | peak / prominence / energy + optional spectral energy |
| S | keypoints; mappable to frames |
| extra | pointer \(\to P^\star\) |

Detection: domain threshold or quantile, **maximal contiguous** exceedance (not block maxima). Tail direction is domain-specific (upper or lower).

### Entry

\[
\mathrm{entry}_k = (E_{\mathrm{txt}}^{(k)},\, E_{\mathrm{data}}^{(k)},\, P^{\star(k)},\, \mathrm{meta}_k)
\]

## System diagram

```
Offline: captions → E_txt;  x → E_data → STFT → P*;  align → entries
Host G (optional freeze): VerbalTS / Scheme C / later TADiff
Each step t → Plugin Π:
  (1) Scheduler: SBD, SEE → g_time
  (2) g_txt from E_txt;  g = g_txt * g_time
  (3) Retriever → fused E, P*
  (4) Binder R_ψ → Δα, Δβ
  (5) Y = (α0 + g Δα) ⊙ S + (β0 + g Δβ);  ISTFT write-back
```

Write-back preference: **edit \(x_t\) then host step** (strategy A).

## Modules

- **HostAdapter:** `get_state` / `get_text` / `set_state` / `editable_mask` (TADiff: future segment only).
- **Scheduler:** SBD (low-frequency drift), SEE (event-band spectral excess).
- **Retriever:** hard filter on \(E_{\mathrm{txt}}\); rank by similarity; skip retrieve if `has_extreme = 0`.
- **Binder \(R_\psi\):** the only module we expect to train first; outputs lattice-shaped \(\Delta\alpha, \Delta\beta_r, \Delta\beta_i\).
- **Affine:** same `CellAffine` idea as Scheme C. On a pure VerbalTS hook, \(\alpha_0=1\), \(\beta_0=0\).

Two deployments (do not conflate in the paper):

1. **Scheme C host:** affine already inside the denoiser; plugin supplies \(\Delta\alpha,\Delta\beta\) on top.
2. **Frozen VerbalTS:** plugin is a pure pre-step wrapper around STFT / ISTFT.
