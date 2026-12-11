"""Mine and visualize cases where VerbalTS V0 fails but Plugin V3.1 recovers the event."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synth-ex"
V0_DIR = ROOT / "outputs" / "verbalts_host"
PL_DIR = ROOT / "outputs" / "host120_plugin_v3_1"
OUT = ROOT / "outputs" / "synthex_diag"

THETA_VIS = 0.45
THETA_EXT = 1.80
TOPO_NAMES = {0: "none", 1: "sharp", 2: "skewed", 3: "double", 4: "plateau"}
REG_NAMES = {0: "none", 1: "sub", 2: "extreme"}
SEG_NAMES = {0: "beginning", 1: "middle", 2: "end"}
SEGMENTS = ((0, 42), (42, 85), (85, 128))


def load_split(split: str) -> dict:
    gt = np.load(DATA / f"{split}_ts.npy")[:, :, 0].astype(np.float32)
    v0 = np.load(V0_DIR / f"gen_{split}.npy").astype(np.float32)
    pl = np.load(PL_DIR / f"gen_{split}.npy").astype(np.float32)
    meta = dict(np.load(DATA / f"{split}_meta_gt.npz"))
    caps = [str(c) for c in np.load(DATA / f"{split}_text_caps.npy", allow_pickle=True)]
    return {"gt": gt, "v0": v0, "pl": pl, "meta": meta, "caps": caps}


def residual(x: np.ndarray, b_gt: np.ndarray) -> np.ndarray:
    return x - b_gt


def signed_peak(r: np.ndarray, ts: int, te: int, pol: int) -> float:
    sl = r[ts : te + 1]
    return float(pol * np.max(pol * sl))


def arg_signed_peak(r: np.ndarray, ts: int, te: int, pol: int) -> int:
    sl = r[ts : te + 1]
    return int(ts + np.argmax(pol * sl))


def count_peaks(r: np.ndarray, ts: int, te: int, pol: int, height: float) -> int:
    y = pol * r[ts : te + 1]
    peaks, _ = find_peaks(y, height=height, distance=5, prominence=0.18)
    return int(len(peaks))


def window_mse(a: np.ndarray, b: np.ndarray, ts: int, te: int) -> float:
    return float(np.mean((a[ts : te + 1] - b[ts : te + 1]) ** 2))


def iter_events(meta: dict, i: int):
    valid = meta["ev_valid"][i]
    for j in range(valid.shape[0]):
        if not bool(valid[j]):
            continue
        ts = int(meta["ev_ts"][i, j])
        te = int(meta["ev_te"][i, j])
        ts = max(0, ts - 2)
        te = min(127, te + 2)
        yield {
            "j": j,
            "seg": int(meta["ev_segment"][i, j]),
            "topo": int(meta["ev_topology"][i, j]),
            "reg": int(meta["ev_regime"][i, j]),
            "pol": int(meta["ev_polarity"][i, j]),
            "center": int(meta["ev_center"][i, j]),
            "ts": ts,
            "te": te,
            "amp": float(meta["ev_amp"][i, j]),
            "hide": bool(meta["ev_hide_int"][i, j]),
        }


def score_event(gt_r, v0_r, pl_r, ev) -> dict | None:
    ts, te, pol = ev["ts"], ev["te"], ev["pol"]
    gt_p = signed_peak(gt_r, ts, te, pol)
    v0_p = signed_peak(v0_r, ts, te, pol)
    pl_p = signed_peak(pl_r, ts, te, pol)
    h = 0.55 if ev["reg"] == 2 else 0.28
    gt_n = count_peaks(gt_r, ts, te, pol, h)
    v0_n = count_peaks(v0_r, ts, te, pol, h)
    pl_n = count_peaks(pl_r, ts, te, pol, h)
    loc_gt = arg_signed_peak(gt_r, ts, te, pol)
    loc_v0 = arg_signed_peak(v0_r, ts, te, pol)
    loc_pl = arg_signed_peak(pl_r, ts, te, pol)
    mse_v0 = window_mse(v0_r, gt_r, ts, te)
    mse_pl = window_mse(pl_r, gt_r, ts, te)
    if mse_pl >= mse_v0 * 0.92:
        return None

    kind = None
    gain = 0.0
    if ev["reg"] == 2 and not ev["hide"] and gt_p >= THETA_EXT:
        if v0_p < 1.05 and pl_p >= 1.65:
            kind = "missing_extreme"
            gain = (pl_p - v0_p) + 0.35 * (mse_v0 - mse_pl)
            if ev["topo"] == 3 and v0_n <= 1 and pl_n >= 2:
                kind = "missing_extreme_double"
                gain += 1.2
    elif ev["reg"] == 1 and not ev["hide"]:
        v0_bad = (v0_p < 0.22) or (v0_p >= THETA_EXT)
        pl_ok = THETA_VIS <= pl_p < 1.72
        if v0_bad and pl_ok:
            kind = "sub_overshoot" if v0_p >= THETA_EXT else "missing_sub"
            gain = abs(v0_p - gt_p) - abs(pl_p - gt_p) + 0.4 * (mse_v0 - mse_pl)
            if ev["topo"] == 3 and v0_n <= 1 and pl_n >= 2:
                kind = "missing_sub_double"
                gain += 1.4
    if kind is None and ev["topo"] == 3 and gt_n >= 2 and v0_n <= 1 and pl_n >= 2:
        kind = "missing_double"
        gain = 1.0 + 0.4 * (mse_v0 - mse_pl) + 0.15 * (pl_p - v0_p)
    if kind is None:
        return None
    loc_gain = abs(loc_v0 - loc_gt) - abs(loc_pl - loc_gt)
    if loc_gain > 6:
        gain += 0.25 * (loc_gain / 10.0)
    return {
        "kind": kind,
        "gain": float(gain),
        "gt_p": gt_p,
        "v0_p": v0_p,
        "pl_p": pl_p,
        "gt_n": gt_n,
        "v0_n": v0_n,
        "pl_n": pl_n,
        "mse_v0": mse_v0,
        "mse_pl": mse_pl,
        **ev,
    }


def mine_split(split: str, pack: dict) -> list[dict]:
    meta = pack["meta"]
    hits = []
    for i in range(len(pack["gt"])):
        b = meta["b_gt"][i]
        gt_r = residual(pack["gt"][i], b)
        v0_r = residual(pack["v0"][i], b)
        pl_r = residual(pack["pl"][i], b)
        best = None
        for ev in iter_events(meta, i):
            rec = score_event(gt_r, v0_r, pl_r, ev)
            if rec is None:
                continue
            if best is None or rec["gain"] > best["gain"]:
                best = rec
        if best is None:
            continue
        hits.append({"split": split, "idx": i, "caption": pack["caps"][i], **best})
    hits.sort(key=lambda d: -d["gain"])
    return hits


def wrap_cap(cap: str, width: int = 92) -> str:
    return "\n".join(textwrap.wrap(cap, width=width)[:3])


def shade_event(ax, rec):
    ax.axvspan(rec["ts"], rec["te"], color="#f5b7b1", alpha=0.22, zorder=0)
    s, e = SEGMENTS[rec["seg"]]
    ax.axvline(s, color="#85929e", ls=":", lw=0.8, alpha=0.7)
    ax.axvline(e, color="#85929e", ls=":", lw=0.8, alpha=0.7)


def plot_case(ax, pack, rec, show_legend: bool):
    i = rec["idx"]
    t = np.arange(128)
    ax.plot(t, pack["gt"][i], color="#1b4f72", lw=1.9, label="Real GT")
    ax.plot(t, pack["v0"][i], color="#7f8c8d", lw=1.3, ls="--", label="VerbalTS (frozen host)")
    ax.plot(t, pack["pl"][i], color="#c0392b", lw=1.75, label="Host + Plugin V3.1")
    shade_event(ax, rec)
    ax.axhline(THETA_EXT, color="#c0392b", ls=":", lw=0.9, alpha=0.85)
    ax.axhline(-THETA_EXT, color="#c0392b", ls=":", lw=0.9, alpha=0.4)
    ax.axhline(THETA_VIS, color="#d68910", ls=":", lw=0.8, alpha=0.7)
    tag = rec.get("tag", "")
    title = (
        f"{rec['split']} #{rec['idx']}    "
        f"host {rec['v0_p']:.2f} → plugin {rec['pl_p']:.2f}  (GT {rec['gt_p']:.2f})\n"
        f"{tag}"
    )
    ax.set_title(title, fontsize=9.3, loc="left", pad=5)
    ax.set_xlim(0, 127)
    ax.grid(alpha=0.22)
    if show_legend:
        ax.legend(fontsize=8, loc="best", framealpha=0.92)
    ax.text(
        0.0,
        -0.16,
        wrap_cap("Caption: " + rec["caption"], 100),
        transform=ax.transAxes,
        fontsize=7.0,
        color="#34495e",
        va="top",
    )


# Hand-picked after preview: host is visually wrong in the captioned window,
# plugin recovers peak / double-peak without needing the ACCR classifier.
CURATED = [
    {
        "split": "test_cf",
        "idx": 31,
        "tag": "Host flattens an extreme two-peak burst at the start",
    },
    {
        "split": "test_id",
        "idx": 805,
        "tag": "Host misses a threshold-exceeding two-peak burst",
    },
    {
        "split": "test_extreme",
        "idx": 538,
        "tag": "Host inverts the mid-window; plugin restores both peaks",
    },
    {
        "split": "test_id",
        "idx": 223,
        "tag": "Host has no mid-window event; plugin recovers the double peak",
    },
    {
        "split": "test_morph_sub",
        "idx": 521,
        "tag": "Mild double peak: host almost silent, plugin stays sub-threshold",
    },
    {
        "split": "test_id",
        "idx": 247,
        "tag": "Host misses a severe early surge; plugin places the shock",
    },
]


def find_hit(hits: list[dict], split: str, idx: int) -> dict | None:
    for rec in hits:
        if rec["split"] == split and rec["idx"] == idx:
            return rec
    return None


def fallback_event(pack: dict, idx: int) -> dict:
    meta = pack["meta"]
    b = meta["b_gt"][idx]
    gt_r = residual(pack["gt"][idx], b)
    v0_r = residual(pack["v0"][idx], b)
    pl_r = residual(pack["pl"][idx], b)
    recs = []
    for ev in iter_events(meta, idx):
        ts, te, pol = ev["ts"], ev["te"], ev["pol"]
        h = 0.55 if ev["reg"] == 2 else 0.28
        recs.append(
            {
                **ev,
                "gt_p": signed_peak(gt_r, ts, te, pol),
                "v0_p": signed_peak(v0_r, ts, te, pol),
                "pl_p": signed_peak(pl_r, ts, te, pol),
                "gt_n": count_peaks(gt_r, ts, te, pol, h),
                "v0_n": count_peaks(v0_r, ts, te, pol, h),
                "pl_n": count_peaks(pl_r, ts, te, pol, h),
                "kind": "curated",
                "gain": 0.0,
                "mse_v0": window_mse(v0_r, gt_r, ts, te),
                "mse_pl": window_mse(pl_r, gt_r, ts, te),
            }
        )
    recs.sort(key=lambda d: abs(d["pl_p"] - d["v0_p"]), reverse=True)
    return recs[0]


def mine_cf_group(pack: dict) -> dict | None:
    meta = pack["meta"]
    groups = {}
    for i in range(len(pack["gt"])):
        gid = int(meta["cf_group_id"][i])
        lvl = int(meta["cf_level"][i])
        groups.setdefault(gid, {})[lvl] = i

    best = None
    for gid, lvls in groups.items():
        if set(lvls) != {0, 1, 2, 3}:
            continue
        i0, i3 = lvls[0], lvls[3]
        b = meta["b_gt"][i3]
        evs = list(iter_events(meta, i3))
        if not evs:
            continue
        ev = max(evs, key=lambda e: e["amp"])
        ts, te, pol = ev["ts"], ev["te"], ev["pol"]
        v0_span = abs(
            signed_peak(residual(pack["v0"][i3], b), ts, te, pol)
            - signed_peak(residual(pack["v0"][i0], b), ts, te, pol)
        )
        pl_span = abs(
            signed_peak(residual(pack["pl"][i3], b), ts, te, pol)
            - signed_peak(residual(pack["pl"][i0], b), ts, te, pol)
        )
        v0_p3 = signed_peak(residual(pack["v0"][i3], b), ts, te, pol)
        pl_p3 = signed_peak(residual(pack["pl"][i3], b), ts, te, pol)
        if v0_span < 0.55 and pl_span > 1.35 and pl_p3 > 1.6 and v0_p3 < 1.15:
            gain = pl_span - v0_span + 0.4 * (pl_p3 - v0_p3)
            rec = {"gid": gid, "lvls": lvls, "gain": gain, "ev": ev, "v0_span": v0_span, "pl_span": pl_span}
            if best is None or gain > best["gain"]:
                best = rec
    return best


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    packs = {s: load_split(s) for s in ["test_extreme", "test_morph_sub", "test_id", "test_cf"]}
    all_hits = []
    for split, pack in packs.items():
        hits = mine_split(split, pack)
        all_hits.extend(hits)
        print(f"{split}: {len(hits)} rescued candidates")
        for rec in hits[:8]:
            print(
                f"  #{rec['idx']:4d} {rec['kind']:24s} gain={rec['gain']:.2f}  "
                f"V0={rec['v0_p']:.2f}/{rec['v0_n']}  PL={rec['pl_p']:.2f}/{rec['pl_n']}  "
                f"GT={rec['gt_p']:.2f}  {REG_NAMES[rec['reg']]} {TOPO_NAMES[rec['topo']]} "
                f"{SEG_NAMES[rec['seg']]}"
            )

    chosen = []
    for spec in CURATED:
        rec = find_hit(all_hits, spec["split"], spec["idx"])
        if rec is None:
            rec = fallback_event(packs[spec["split"]], spec["idx"])
            rec["split"] = spec["split"]
            rec["idx"] = spec["idx"]
            rec["caption"] = packs[spec["split"]]["caps"][spec["idx"]]
        rec["tag"] = spec["tag"]
        chosen.append(rec)

    fig, axes = plt.subplots(3, 2, figsize=(14.8, 13.8))
    for ax, rec in zip(axes.ravel(), chosen):
        plot_case(ax, packs[rec["split"]], rec, show_legend=(ax is axes[0, 0]))
        ax.set_xlabel("t")
    fig.suptitle(
        "Plugin V3.1 rescue cases  |  frozen VerbalTS misses the captioned event; gated STFT affine recovers it",
        fontsize=12.5,
        y=0.995,
    )
    fig.subplots_adjust(hspace=0.78, wspace=0.20, top=0.93, bottom=0.05, left=0.05, right=0.99)
    grid_png = OUT / "v31_rescue_cases.png"
    fig.savefig(grid_png, dpi=170)
    plt.close(fig)
    print(f"Wrote {grid_png}")

    fig2, axes2 = plt.subplots(2, 2, figsize=(13.6, 8.8))
    for ax, rec in zip(axes2.ravel(), chosen[:4]):
        plot_case(ax, packs[rec["split"]], rec, show_legend=(ax is axes2[0, 0]))
        ax.set_xlabel("t")
    fig2.suptitle(
        "Clearest V3.1 rescues   |   pink = captioned event window;   red dotted = θ_ext = 1.8",
        fontsize=12,
        y=0.995,
    )
    fig2.subplots_adjust(hspace=0.78, wspace=0.18, top=0.90, bottom=0.08, left=0.05, right=0.99)
    poster_png = OUT / "v31_rescue_poster.png"
    fig2.savefig(poster_png, dpi=175)
    plt.close(fig2)
    print(f"Wrote {poster_png}")

    cf = mine_cf_group(packs["test_cf"])
    if cf is not None:
        pack = packs["test_cf"]
        labels = ["0 none", "1 mild single", "2 mild double", "3 extreme double"]
        colors = ["#7f8c8d", "#2e86c1", "#117864", "#c0392b"]
        fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.2), constrained_layout=True)
        t = np.arange(128)
        ev = cf["ev"]
        for ax, key, title in (
            (axes[0], "gt", "Real GT (same background, 4 edits)"),
            (axes[1], "v0", "VerbalTS host: four levels collapse"),
            (axes[2], "pl", "Host + Plugin V3.1: levels separate"),
        ):
            for lvl in range(4):
                i = cf["lvls"][lvl]
                ax.plot(t, pack[key][i], color=colors[lvl], lw=1.55, label=labels[lvl], alpha=0.92)
            ax.axvspan(ev["ts"], ev["te"], color="#f5b7b1", alpha=0.18, zorder=0)
            ax.axhline(THETA_EXT, color="#c0392b", ls=":", lw=0.9)
            ax.axhline(THETA_VIS, color="#d68910", ls=":", lw=0.8)
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.22)
            ax.set_xlim(0, 127)
        axes[0].legend(fontsize=8, ncol=2, loc="upper right")
        cap3 = wrap_cap(pack["caps"][cf["lvls"][3]], 88)
        fig.suptitle(
            f"Test-CF group {cf['gid']}  |  same background, four captioned edit levels\n"
            f"Host peak-span {cf['v0_span']:.2f} (levels collapse)   vs   plugin {cf['pl_span']:.2f}\n"
            f"Level-3 caption: {cap3}",
            fontsize=11,
        )
        cf_png = OUT / "v31_rescue_cf_group.png"
        fig.savefig(cf_png, dpi=170)
        plt.close(fig)
        print(f"Wrote {cf_png}  group={cf['gid']}")
        cf_dump = {
            "gid": int(cf["gid"]),
            "indices": {str(k): int(v) for k, v in cf["lvls"].items()},
            "v0_span": cf["v0_span"],
            "pl_span": cf["pl_span"],
        }
    else:
        cf_dump = None
        print("No CF group passed the collapse/recovery filter")

    dump = []
    for rec in chosen:
        dump.append(
            {
                k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v)
                for k, v in rec.items()
                if k != "caption"
            }
            | {"caption": rec["caption"]}
        )
    out_json = OUT / "v31_rescue_cases.json"
    out_json.write_text(json.dumps({"cases": dump, "cf_group": cf_dump}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
