# Three contributions

One-line claim:

> A plugin for extreme-event fidelity in text-conditioned time-series generation: (1) a dual text–data extreme library with spectral prototypes; (2) conflict governance at intervention time; (3) selective diffusion-step control under a text gate and a spectral schedule — improving event fidelity while keeping caption adherence, without finetuning the host.

## C1. Dual library (what)

Offline \(E_{\mathrm{txt}}\) (custom slots) + \(E_{\mathrm{data}}\) (adapted EES) + \(P^\star_{\mathrm{STFT}}\) (STFT of data events). Replaces E4GEN’s online EES head / DCT-NIS.

Required ablations: drop \(P^\star\); text-only; data-only; random \(P^\star\).

Reviewer risk: “this is just retrieval + prototypes.” Stress: **text-conditioned plugin**, \(P^\star\) derived from EES events, metrics split from ContSG adherence.

## C2. Conflict governance (who decides)

At sample time: text controls switch / segment / count / order; data controls shape and prototype. Hard conflict: **text priority**, then clip / re-bucket / down-weight \(P^\star\).

Required ablations: no priority (blind average or data overwrites text) vs governance; a table on the conflict subset only.

Reviewer risk: a paragraph of priority with no experiment.

## C3. Selective diffusion-step intervention (when × whether)

\(g = g_{\mathrm{txt}}\cdot g_{\mathrm{time}}\); affine only on selected steps; host can stay frozen.

Required ablations: no \(g_{\mathrm{txt}}\); always-on window; wrong-step / off-window; \(\pm\)plugin on the same host.

Reviewer risk: “this is E4GEN Activator.” Stress: spectral criteria + text gate + frozen-host plugin, not unconditional end-to-end control.

## They are not interchangeable

```
C1 supplies what
C3 decides whether × when
C2 decides how the two sources are cut when both fire
     ↓
STFT affine = how (method surface; not a fourth contribution)
```

- Without C2: C1 is dual-head driving on OOD / coarse slots.
- Without C3: skeleton damage or false spikes on non-extreme captions.
- Without C1: C2/C3 have nothing interpretable to retrieve.
