# Scheduler and conflict governance

## Why not copy BD / OES

BD / OES are E4GEN §4.1 (time-domain backbone drift + MAD outlier emergence). Our control surface is STFT, so we keep only the **structure** “skeleton stable \(\wedge\) extreme not yet committed” and implement it with **spectral** scores.

## SBD / SEE (spectral when)

Let \(S(t)=\mathrm{STFT}(\hat x_0(t))\). Low band \(\mathcal{B}_{\mathrm{lo}}\), event band \(\mathcal{B}_{\mathrm{ev}}\).

**SBD — Spectral Backbone Drift** (replaces BD): relative change of low-frequency magnitude between adjacent steps. Small \(\Rightarrow\) slow spectral skeleton is in place.

**SEE — Spectral Extreme Emergence** (replaces OES): excess of the event band over a robust background (e.g. per-frequency median). Small \(\Rightarrow\) spike not yet locked; good time to write \(\Delta\alpha,\Delta\beta\).

Window:

\[
\mathcal{R}_{\mathrm{CA}} = \{ t: \mathrm{SBD}(t)\le\tau_{\mathrm{SBD}} \wedge \mathrm{SEE}(t)\le\tau_{\mathrm{SEE}} \}
\]

Then grid-search \(t_{\mathrm{CA}}\). \(g_{\mathrm{time}}(t)\) is a step or a smooth ramp. Optional later: a CrossTF-style time–frequency disagreement score, intersected with \(\mathcal{R}_{\mathrm{CA}}\).

Name them **SBD / SEE**, not BD / OES. Phrase: *inspired by E4GEN when-criteria, STFT-native*.

## Text gate (whether)

\[
g_{\mathrm{txt}} =
\begin{cases}
1 & \text{extreme trigger in } E_{\mathrm{txt}} \\
0 & \text{otherwise}
\end{cases}
\qquad
g = g_{\mathrm{txt}}\cdot g_{\mathrm{time}}
\]

If `has_extreme = 0`, skip retrieve. This is what stops the plugin from attacking ordinary captions.

## Conflict rules (summary)

| Decision | Owner |
|----------|--------|
| Plugin on/off | text (\(g_{\mathrm{txt}}\)) |
| Segment, count, order | text |
| Shape / energy template | data (\(P^\star\)) |
| Hard clash (e.g. text says one early peak, prototype is two late peaks) | **text wins**; crop, re-bucket, or down-weight \(P^\star\) |

Building the library (aligning caption slots with data events) is **not** the same as resolving conflicts at sample time. C1 is construction; C2 is the fight when both sources fire.
