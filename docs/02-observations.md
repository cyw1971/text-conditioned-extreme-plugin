# Three observations (text-conditioned analogue of E4GEN §2)

## Observation I — Caption match \(\neq\) event-level extreme fidelity

Text-conditioned models often hit coarse semantics (there is a peak; roughly which third of the series) while flattening prominence, relative height, multi-peak shape, or unusual order. FID can still look acceptable.

**Design:** report ContSG-style adherence and extreme-event metrics **separately**. The plugin’s job is the event, not a second copy of global caption match.

## Observation II — Coarse-to-fine; intervene when the skeleton is stable and the spike is not yet fixed

Early diffusion steps settle trend and main period (low-frequency structure). Local shocks and mid/high-energy cells form later. Pushing extremes for the whole trajectory wrecks the skeleton; pushing too late cannot reshape a peak that is already committed.

**Design:** a **when** window from SBD \(\wedge\) SEE, not a full-horizon boost.

## Observation III — Two extreme semantics: text slots are specifiable; data events reuse spectral shape

(a) Text \(\to\) custom \(E_{\mathrm{txt}}\).  
(b) Thresholded contiguous segments \(\to\) adapted EES \(E_{\mathrm{data}}\); similar events cluster as \(P^\star\) under the **same** STFT used by the plugin.

**Design:** offline dual library answers *what*; STFT affine answers *how*; no online EES predictor / DCT-NIS.

## Bridge

| Observation | Method block |
|-------------|--------------|
| I | Plugin target = extreme fidelity; split metrics from ContSG |
| II | Scheduler: SBD \(\wedge\) SEE \(\to t_{\mathrm{CA}}\), \(g_{\mathrm{time}}\) |
| III | Dual library + binder \(\to (\Delta\alpha,\Delta\beta)\) |

## Interpretability (task 2)

| Question | Module | What to show |
|----------|--------|----------------|
| When | SBD / SEE + \(g_{\mathrm{time}}\) | curves; ablate always-on / off-window |
| Whether | \(g_{\mathrm{txt}}\) | plugin off on non-extreme captions |
| What | retrieved entry | slots, EES, \(P^\star\) heatmap |
| How | \(\Delta\alpha,\Delta\beta\) | energy band of \(\alpha\); write-in cells of \(\beta\); overlay before/after ISTFT |
| Dual-source split | conflict rules | segment/order follow text; shape/energy follow data |

## Zero-finetune check on synthetic data (task 3)

Host: **frozen** VerbalTS (or the same family). Control: STFT \(\to\) affine \(\to\) ISTFT write-back \(\to\) host `denoise_step`.

Tiers:

1. **P0** analytic \(\Delta\alpha \propto |P^\star|/(|S|+\varepsilon)\) on an event mask; no training.
2. **P1** retrieve by \(E_{\mathrm{txt}}\) + same analytic map.
3. **P2** (optional) freeze host, train only binder \(R_\psi\).
