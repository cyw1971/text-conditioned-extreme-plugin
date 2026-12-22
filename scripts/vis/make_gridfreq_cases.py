import json
import pathlib
import textwrap

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

d = pathlib.Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2\data\grid-freq-16k")
meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
mu, sd, thr = float(meta["mu"]), float(meta["sd"]), float(meta["raw_threshold"])
caps = np.load(d / "test_text_caps.npy", allow_pickle=True)
z = np.load(d / "test_meta_gt.npz", allow_pickle=True)
raw_ts = np.squeeze(z["raw_ts"])
b_raw = np.squeeze(z["b_gt"]) * sd + mu
ev_v, ev_ts, ev_te, ev_pol, ev_prom = z["ev_valid"], z["ev_ts"], z["ev_te"], z["ev_polarity"], z["ev_prominence"]

pos_i = next(i for i in range(len(raw_ts)) if ev_v[i].any() and all(ev_pol[i, j] > 0 for j in range(3) if ev_v[i, j]) and raw_ts[i].max() > 0.19)
neg_i = next(i for i in range(len(raw_ts)) if ev_v[i].any() and all(ev_pol[i, j] < 0 for j in range(3) if ev_v[i, j]) and raw_ts[i].min() < -0.19)
mix_i = next(i for i in range(len(raw_ts)) if ev_v[i].any() and any(ev_pol[i, j] > 0 for j in range(3) if ev_v[i, j]) and any(ev_pol[i, j] < 0 for j in range(3) if ev_v[i, j]))
nrm_i = next(i for i in range(len(raw_ts)) if (not ev_v[i].any()) and np.max(np.abs(raw_ts[i])) < 0.12 and np.std(raw_ts[i]) > 0.03)

picked = [
    ("Extreme · Positive Over-Freq Spike", pos_i),
    ("Extreme · Negative Under-Freq Drop", neg_i),
    ("Extreme · Bipolar Mixed Excursions", mix_i),
    ("Normal (|Δf| < 0.150 Hz)", nrm_i),
]
fig, axes = plt.subplots(2, 2, figsize=(15, 8.8), constrained_layout=True)
x = np.arange(128)
for ax, (lbl, idx) in zip(axes.flat, picked):
    y = raw_ts[idx]
    ax.plot(x, y, color="#1f4e79", lw=1.8, label=r"Ground Truth $\Delta f_{gt}$")
    ax.axhline(thr, color="#dc2626", lw=1.2, ls=":", label=f"Thresholds (±{thr:.3f} Hz)")
    ax.axhline(-thr, color="#dc2626", lw=1.2, ls=":")
    ev_strs = []
    for j in range(ev_v.shape[1]):
        if not ev_v[idx, j]:
            continue
        s, e = int(ev_ts[idx, j]), int(ev_te[idx, j])
        pol = "+" if int(ev_pol[idx, j]) > 0 else "-"
        ax.axvspan(s, e, color="#fca5a5", alpha=0.45)
        ev_strs.append(f"[{s},{e}] ({pol}) prom_z={float(ev_prom[idx, j]):.2f}")
    ev_line = " | ".join(ev_strs) if ev_strs else "No annotated extreme event"
    cap_w = "\n".join(textwrap.wrap(f'Caption: "{caps[idx]}"', width=76)[:3])
    ax.set_title(f"{lbl} — test #{idx} | max|Δf|={np.max(np.abs(y)):.3f} Hz", fontsize=10.5, fontweight="bold")
    ax.set_xlabel(f"{ev_line}\n{cap_w}", fontsize=8.0, loc="left", color="#334155")
    ax.set_ylabel("Δf (Hz)", fontsize=9)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.85)
fig.suptitle("Grid-Freq (test): Bipolar Annotated Cases (±0.150 Hz around 50.0 Hz)", fontsize=12.5, fontweight="bold")
outp = pathlib.Path(r"D:\极值增强文本生成插件\stft-extreme-plugin-v2\docs\assets\cases\gridfreq16k_cases.png")
fig.savefig(outp, dpi=180)
print("Saved", outp)
