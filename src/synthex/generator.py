"""Synth-EX: Text-Conditioned Extreme & Local-Morphology Benchmark Generator.

Designed to expose conditional-mean smoothing, tail-rarity collapse, and
phase/topology blurring in standard text-to-series diffusion models while
providing exact ground-truth baselines, residuals, and event metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

LENGTH = 128
SEGMENTS: Tuple[Tuple[int, int], ...] = ((0, 42), (42, 85), (85, 128))
SEGMENT_NAMES = ("beginning", "middle", "end")

TRENDS = ("linear", "quadratic", "exponential", "logistic")
DIRECTIONS = ("up", "down")
SEASONS = (0, 1, 2, 3)

# Physical residual thresholds
THETA_VIS = 0.45
THETA_EXT = 1.80

# Topologies
TOPO_NONE = 0
TOPO_SHARP = 1
TOPO_SKEWED = 2
TOPO_DOUBLE = 3
TOPO_SLOW_FALL = 4
TOPO_PLATEAU = TOPO_SLOW_FALL  # backwards-compatible alias
TOPO_NAMES = ("none", "sharp_impulse", "skewed_surge", "double_peaks", "slow_fall_drop")

# Regimes
REGIME_NONE = 0
REGIME_SUB = 1
REGIME_EXT = 2
REGIME_NAMES = ("none", "sub_threshold", "extreme")

MAX_EVENTS = 3  # at most 1 event group per segment (3 segments)


@dataclass
class EventSpec:
    segment: int
    topology: int
    regime: int
    polarity: int  # +1 peak, -1 sag/drop
    center: int
    ts: int
    te: int
    amp: float
    param_a: float  # width or spacing
    param_b: float  # asymmetry or ratio
    hide_intensity: bool = False


def trend_component(kind: str, direction: str) -> np.ndarray:
    if kind == "linear":
        values = np.linspace(0.0, 1.0, LENGTH)
    elif kind == "quadratic":
        values = np.linspace(0.0, 1.0, LENGTH) ** 2
    elif kind == "exponential":
        grid = np.linspace(-6.0, 6.0, LENGTH)
        raw = np.exp(grid)
        values = (raw - raw.min()) / (raw.max() - raw.min())
    else:
        grid = np.linspace(-8.0, 8.0, LENGTH)
        values = 1.0 / (1.0 + np.exp(-grid))
    values = (values - 0.5) * 2.2  # [-1.1, 1.1]
    return (-values if direction == "down" else values).astype(np.float32)


def season_component(cycles: int, rng: np.random.Generator) -> Tuple[np.ndarray, float, float]:
    if cycles == 0:
        return np.zeros(LENGTH, dtype=np.float32), 0.0, 0.0
    grid = np.linspace(0.0, 1.0, LENGTH, endpoint=False)
    amp = float(rng.uniform(0.35, 0.65))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    wave = amp * np.sin(2.0 * np.pi * cycles * grid + phase)
    return wave.astype(np.float32), amp, phase


def ar1_noise(rng: np.random.Generator, sigma: float = 0.05, phi: float = 0.35) -> np.ndarray:
    eps = rng.normal(0.0, sigma, LENGTH)
    out = np.zeros(LENGTH, dtype=np.float32)
    out[0] = eps[0]
    for t in range(1, LENGTH):
        out[t] = phi * out[t - 1] + eps[t]
    return out


def _pick_context_center(
    seg: int,
    margin: int,
    cycles: int,
    phase: float,
    polarity: int,
    rng: np.random.Generator,
) -> int:
    s, e = SEGMENTS[seg]
    lo, hi = s + margin, e - margin - 1
    if lo >= hi:
        return (s + e) // 2

    # 70% context-aligned to local seasonal peak (polarity=+1) or trough (polarity=-1)
    if cycles > 0 and rng.random() < 0.70:
        t_grid = np.arange(lo, hi + 1)
        angles = 2.0 * np.pi * cycles * (t_grid / LENGTH) + phase
        target = np.sin(angles) if polarity > 0 else -np.sin(angles)
        best_t = int(t_grid[int(np.argmax(target))])
        jitter = int(rng.integers(-4, 5))
        return int(np.clip(best_t + jitter, lo, hi))

    return int(rng.integers(lo, hi + 1))


def render_event_waveform(spec: EventSpec) -> np.ndarray:
    """Render zero-baseline local event waveform of length LENGTH."""
    t = np.arange(LENGTH, dtype=np.float64)
    w = np.zeros(LENGTH, dtype=np.float64)

    if spec.topology == TOPO_SHARP:
        # Smooth Gaussian-Laplacian sharp impulse (width sigma ~ 2.0 - 3.2)
        sigma = spec.param_a
        w = np.exp(-0.5 * ((t - spec.center) / sigma) ** 2)
    elif spec.topology == TOPO_SKEWED:
        # Fast-rise, slow-decay double-exponential surge
        tau_rise = 1.4
        tau_decay = spec.param_a  # 5.0 - 8.5
        dt = t - spec.center
        left = np.exp(dt / tau_rise)
        right = np.exp(-dt / tau_decay)
        w = np.where(dt <= 0.0, left, right)
        w = w * (np.abs(dt) <= 22.0)
    elif spec.topology == TOPO_DOUBLE:
        # Two narrow peaks inside the same STFT window (spacing 9 - 13)
        d = spec.param_a
        ratio = spec.param_b  # second peak relative height (0.75 - 1.15)
        sigma = 2.1
        c1 = spec.center - d / 2.0
        c2 = spec.center + d / 2.0
        p1 = np.exp(-0.5 * ((t - c1) / sigma) ** 2)
        p2 = ratio * np.exp(-0.5 * ((t - c2) / sigma) ** 2)
        w = p1 + p2
    elif spec.topology == TOPO_SLOW_FALL:
        # Slow-rise, fast-fall double-exponential wave (phase-conjugate mirror of skewed_surge)
        tau_rise = spec.param_a  # 5.2 - 8.2
        tau_fall = 1.4
        dt = t - spec.center
        left = np.exp(dt / tau_rise)
        right = np.exp(-dt / tau_fall)
        w = np.where(dt <= 0.0, left, right)
        w = w * (np.abs(dt) <= 22.0)

    peak_val = float(np.max(np.abs(w)))
    if peak_val > 1e-8:
        w = w / peak_val
    return (spec.polarity * spec.amp * w).astype(np.float32)


def sample_gpd_extreme(rng: np.random.Generator, xi: float = 0.25, sigma: float = 0.55) -> float:
    """Sample heavy-tailed amplitude above THETA_EXT using Generalized Pareto."""
    u = float(rng.uniform(0.05, 0.99))
    excess = (sigma / xi) * ((1.0 - u) ** (-xi) - 1.0)
    val = THETA_EXT + 0.15 + excess
    return float(np.clip(val, 1.95, 4.00))


def sample_event_for_segment(
    seg: int,
    regime: int,
    cycles: int,
    phase: float,
    rng: np.random.Generator,
    force_topology: int | None = None,
    force_polarity: int | None = None,
    hide_intensity_prob: float = 0.30,
) -> EventSpec | None:
    if regime == REGIME_NONE:
        return None

    if force_topology is not None:
        topo = force_topology
    else:
        topo = int(rng.choice([TOPO_SHARP, TOPO_SKEWED, TOPO_DOUBLE, TOPO_PLATEAU], p=[0.32, 0.24, 0.28, 0.16]))

    if force_polarity is not None:
        polarity = force_polarity
    else:
        # Plateaus and skewed surges are mostly positive, sharp/double can be peak or sag
        if topo in (TOPO_SHARP, TOPO_DOUBLE):
            polarity = 1 if rng.random() < 0.72 else -1
        else:
            polarity = 1 if rng.random() < 0.85 else -1

    if regime == REGIME_SUB:
        amp = float(rng.uniform(0.65, 1.55))
    else:
        amp = sample_gpd_extreme(rng)

    if topo == TOPO_SHARP:
        param_a = float(rng.uniform(2.0, 3.1))
        param_b = 1.0
        margin = 8
    elif topo == TOPO_SKEWED:
        param_a = float(rng.uniform(5.2, 8.2))
        param_b = 1.0
        margin = 12
    elif topo == TOPO_DOUBLE:
        param_a = float(rng.uniform(9.0, 13.0))
        param_b = float(rng.choice([1.0, 0.82, 1.15]))
        margin = 12
    else:
        param_a = float(rng.uniform(5.2, 8.2))
        param_b = 1.0
        margin = 12

    center = _pick_context_center(seg, margin, cycles, phase, polarity, rng)
    spec = EventSpec(
        segment=seg,
        topology=topo,
        regime=regime,
        polarity=polarity,
        center=center,
        ts=max(SEGMENTS[seg][0], center - margin),
        te=min(SEGMENTS[seg][1] - 1, center + margin),
        amp=amp,
        param_a=param_a,
        param_b=param_b,
        hide_intensity=(rng.random() < hide_intensity_prob),
    )
    # Refine [ts, te] to contiguous support > 0.25 * amp
    wave = np.abs(render_event_waveform(spec))
    active = np.where(wave >= 0.25 * amp)[0]
    if active.size > 0:
        spec.ts = int(active[0])
        spec.te = int(active[-1])
    return spec


# --- Diverse Natural Language Templates ---

_SEG_PHRASES = {
    0: ["at the beginning", "in the early stage", "near the start", "during the initial phase"],
    1: ["in the middle", "around the mid-section", "during the central part", "midway through"],
    2: ["at the end", "towards the end", "in the final stage", "near the tail"],
}

_TREND_TEMPLATES = [
    "The overall series follows {a_trend} {direction}ward trend",
    "Globally, the curve exhibits {a_trend} {direction}ward trajectory",
    "The underlying trend is {trend} and moves {direction}",
]

_SEASON_TEMPLATES = [
    "with {season_desc}",
    "accompanied by {season_desc}",
    "superimposed on {season_desc}",
]

_INTENSITY_SUB = ["mild", "moderate", "normal-range", "visible yet sub-threshold"]
_INTENSITY_EXT = ["extreme", "severe", "abruptly large", "threshold-exceeding"]

_TOPO_PHRASES = {
    (TOPO_SHARP, 1): ["single peak", "sharp spike", "narrow impulse peak"],
    (TOPO_SHARP, -1): ["single sag", "sharp dip", "narrow downward drop"],
    (TOPO_SKEWED, 1): ["rapid-rise slow-decay surge", "asymmetric upward shock", "steep jump with a gradual tail"],
    (TOPO_SKEWED, -1): ["rapid-drop slow-recovery plunge", "asymmetric downward shock", "steep fall with a gradual rebound"],
    (TOPO_DOUBLE, 1): ["double peaks", "pair of closely spaced peaks", "two-peak burst"],
    (TOPO_DOUBLE, -1): ["double sags", "pair of closely spaced dips", "two-trough drop"],
    (TOPO_SLOW_FALL, 1): ["slow-rise sharp-drop peak", "gradual climb with sudden fall", "ramps up then plunges"],
    (TOPO_SLOW_FALL, -1): ["gradual dip with abrupt recovery", "slow decline and sharp rebound", "slow-fall fast-rebound trough"],
}

_EVENT_SENT_TEMPLATES = [
    "There is {art_desc} {seg_phrase}.",
    "A {desc} occurs {seg_phrase}.",
    "The segment {seg_phrase} contains {art_desc}.",
]


def _article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def render_caption(
    trend: str,
    direction: str,
    cycles: int,
    events: List[EventSpec],
    rng: np.random.Generator,
) -> str:
    a_trend = f"{_article(trend)} {trend}"
    t_str = rng.choice(_TREND_TEMPLATES).format(a_trend=a_trend, trend=trend, direction=direction)
    if cycles == 0:
        s_desc = rng.choice(["no seasonal cycle", "zero seasonality", "no periodic oscillation"])
    elif cycles == 1:
        s_desc = rng.choice(["1 seasonal cycle", "a single periodic cycle"])
    else:
        s_desc = rng.choice([f"{cycles} seasonal cycles", f"periodic oscillation of {cycles} cycles"])
    s_str = rng.choice(_SEASON_TEMPLATES).format(season_desc=s_desc)
    bg_sentence = f"{t_str}, {s_str}."

    if not events:
        no_ev = rng.choice([
            "No local spikes or extreme anomalies appear throughout the series.",
            "The entire sequence remains smooth without abrupt local events.",
            "No localized peaks or drops occur in any segment.",
        ])
        return f"{bg_sentence} {no_ev}"

    ev_sentences: List[str] = []
    for ev in sorted(events, key=lambda x: x.segment):
        seg_phrase = str(rng.choice(_SEG_PHRASES[ev.segment]))
        topo_phrase = str(rng.choice(_TOPO_PHRASES[(ev.topology, ev.polarity)]))
        if ev.hide_intensity:
            desc = topo_phrase
        elif ev.regime == REGIME_SUB:
            adj = str(rng.choice(_INTENSITY_SUB))
            desc = f"{adj} {topo_phrase}"
        else:
            adj = str(rng.choice(_INTENSITY_EXT))
            desc = f"{adj} {topo_phrase}"
        art_desc = f"{_article(desc)} {desc}"
        sent = str(rng.choice(_EVENT_SENT_TEMPLATES)).format(
            desc=desc, art_desc=art_desc, seg_phrase=seg_phrase
        )
        ev_sentences.append(sent)

    if rng.random() < 0.35:
        rng.shuffle(ev_sentences)
    return " ".join([bg_sentence] + ev_sentences)


def pack_meta(
    b_gt: np.ndarray,
    r_gt: np.ndarray,
    trend_id: np.ndarray,
    dir_id: np.ndarray,
    cycles: np.ndarray,
    events_list: List[List[EventSpec]],
) -> Dict[str, np.ndarray]:
    n = len(events_list)
    meta: Dict[str, np.ndarray] = {
        "b_gt": np.stack(b_gt).astype(np.float32),
        "r_gt": np.stack(r_gt).astype(np.float32),
        "trend_id": np.asarray(trend_id, dtype=np.int8),
        "dir_id": np.asarray(dir_id, dtype=np.int8),
        "cycles": np.asarray(cycles, dtype=np.int8),
        "ev_valid": np.zeros((n, MAX_EVENTS), dtype=np.bool_),
        "ev_segment": np.zeros((n, MAX_EVENTS), dtype=np.int8),
        "ev_topology": np.zeros((n, MAX_EVENTS), dtype=np.int8),
        "ev_regime": np.zeros((n, MAX_EVENTS), dtype=np.int8),
        "ev_polarity": np.zeros((n, MAX_EVENTS), dtype=np.int8),
        "ev_center": np.zeros((n, MAX_EVENTS), dtype=np.int16),
        "ev_ts": np.zeros((n, MAX_EVENTS), dtype=np.int16),
        "ev_te": np.zeros((n, MAX_EVENTS), dtype=np.int16),
        "ev_amp": np.zeros((n, MAX_EVENTS), dtype=np.float32),
        "ev_hide_int": np.zeros((n, MAX_EVENTS), dtype=np.bool_),
    }
    for i, evs in enumerate(events_list):
        for j, ev in enumerate(sorted(evs, key=lambda x: x.segment)[:MAX_EVENTS]):
            meta["ev_valid"][i, j] = True
            meta["ev_segment"][i, j] = ev.segment
            meta["ev_topology"][i, j] = ev.topology
            meta["ev_regime"][i, j] = ev.regime
            meta["ev_polarity"][i, j] = ev.polarity
            meta["ev_center"][i, j] = ev.center
            meta["ev_ts"][i, j] = ev.ts
            meta["ev_te"][i, j] = ev.te
            meta["ev_amp"][i, j] = ev.amp
            meta["ev_hide_int"][i, j] = ev.hide_intensity
    return meta


def generate_split(
    n: int,
    mode: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Generate a dataset split: mode in {'id', 'extreme', 'morph_sub'}."""
    ts_all = np.zeros((n, LENGTH, 1), dtype=np.float32)
    caps_all: List[str] = []
    b_list, r_list, trend_ids, dir_ids, cyc_list, evs_all = [], [], [], [], [], []

    for _ in range(n):
        t_idx = int(rng.integers(0, len(TRENDS)))
        d_idx = int(rng.integers(0, len(DIRECTIONS)))
        cyc = int(SEASONS[int(rng.integers(0, len(SEASONS)))])
        trend_w = trend_component(TRENDS[t_idx], DIRECTIONS[d_idx])
        season_w, _, phase = season_component(cyc, rng)
        noise_w = ar1_noise(rng)
        b_gt = trend_w + season_w

        # Decide segment regimes
        if mode == "id":
            # Realistic scarcity: 55% none, 35% sub-threshold, 10% extreme per segment
            regimes = [int(rng.choice([REGIME_NONE, REGIME_SUB, REGIME_EXT], p=[0.55, 0.35, 0.10])) for _ in range(3)]
            hide_prob = 0.30
        elif mode == "extreme":
            regimes = [int(rng.choice([REGIME_NONE, REGIME_SUB, REGIME_EXT], p=[0.60, 0.25, 0.15])) for _ in range(3)]
            ext_seg = int(rng.integers(0, 3))
            regimes[ext_seg] = REGIME_EXT
            hide_prob = 0.0  # explicitly request extreme
        elif mode == "morph_sub":
            regimes = [REGIME_NONE, REGIME_NONE, REGIME_NONE]
            sub_seg = int(rng.integers(0, 3))
            regimes[sub_seg] = REGIME_SUB
            if rng.random() < 0.30:
                other = (sub_seg + int(rng.integers(1, 3))) % 3
                regimes[other] = REGIME_SUB
            hide_prob = 0.0  # explicitly request sub-threshold
        else:
            raise ValueError(f"Unknown mode: {mode}")

        events: List[EventSpec] = []
        r_gt = np.zeros(LENGTH, dtype=np.float32)
        for seg, reg in enumerate(regimes):
            force_topo = None
            if mode == "morph_sub" and reg == REGIME_SUB:
                force_topo = int(rng.choice([TOPO_DOUBLE, TOPO_SKEWED, TOPO_SHARP], p=[0.45, 0.35, 0.20]))
            ev = sample_event_for_segment(seg, reg, cyc, phase, rng, force_topology=force_topo, hide_intensity_prob=hide_prob)
            if ev is not None:
                events.append(ev)
                r_gt += render_event_waveform(ev)

        x = b_gt + noise_w + r_gt
        ts_all[len(caps_all), :, 0] = x
        caps_all.append(render_caption(TRENDS[t_idx], DIRECTIONS[d_idx], cyc, events, rng))
        b_list.append(b_gt)
        r_list.append(r_gt)
        trend_ids.append(t_idx)
        dir_ids.append(d_idx)
        cyc_list.append(cyc)
        evs_all.append(events)

    meta = pack_meta(b_list, r_list, trend_ids, dir_ids, cyc_list, evs_all)
    return ts_all, np.array(caps_all, dtype=object), meta


def generate_counterfactual_quads(
    n_groups: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Generate 4-way counterfactual edits sharing the exact same background:
    (0) none -> (1) mild single peak -> (2) mild double peaks -> (3) extreme double-peak surge.
    Total samples = 4 * n_groups.
    """
    total = 4 * n_groups
    ts_all = np.zeros((total, LENGTH, 1), dtype=np.float32)
    caps_all: List[str] = []
    b_list, r_list, trend_ids, dir_ids, cyc_list, evs_all = [], [], [], [], [], []
    group_ids = np.zeros(total, dtype=np.int32)
    quad_levels = np.zeros(total, dtype=np.int8)

    idx = 0
    for g in range(n_groups):
        t_idx = int(rng.integers(0, len(TRENDS)))
        d_idx = int(rng.integers(0, len(DIRECTIONS)))
        cyc = int(SEASONS[int(rng.integers(0, len(SEASONS)))])
        trend_w = trend_component(TRENDS[t_idx], DIRECTIONS[d_idx])
        season_w, _, phase = season_component(cyc, rng)
        noise_w = ar1_noise(rng)
        b_gt = trend_w + season_w
        seg = int(rng.integers(0, 3))

        # Fixed shared center inside segment for clean counterfactual comparison
        shared_center = _pick_context_center(seg, 12, cyc, phase, 1, rng)
        sub_amp = float(rng.uniform(0.85, 1.35))
        ext_amp = sample_gpd_extreme(rng)

        specs_per_level: List[List[EventSpec]] = [
            [],
            [EventSpec(seg, TOPO_SHARP, REGIME_SUB, 1, shared_center, shared_center - 5, shared_center + 5, sub_amp, 2.4, 1.0)],
            [EventSpec(seg, TOPO_DOUBLE, REGIME_SUB, 1, shared_center, shared_center - 9, shared_center + 9, sub_amp, 10.5, 1.0)],
            [EventSpec(seg, TOPO_DOUBLE, REGIME_EXT, 1, shared_center, shared_center - 9, shared_center + 9, ext_amp, 10.5, 1.0)],
        ]

        for lvl, evs in enumerate(specs_per_level):
            r_gt = np.zeros(LENGTH, dtype=np.float32)
            for ev in evs:
                w = render_event_waveform(ev)
                active = np.where(np.abs(w) >= 0.25 * ev.amp)[0]
                if active.size > 0:
                    ev.ts, ev.te = int(active[0]), int(active[-1])
                r_gt += w
            ts_all[idx, :, 0] = b_gt + noise_w + r_gt
            caps_all.append(render_caption(TRENDS[t_idx], DIRECTIONS[d_idx], cyc, evs, rng))
            b_list.append(b_gt)
            r_list.append(r_gt)
            trend_ids.append(t_idx)
            dir_ids.append(d_idx)
            cyc_list.append(cyc)
            evs_all.append(evs)
            group_ids[idx] = g
            quad_levels[idx] = lvl
            idx += 1

    meta = pack_meta(b_list, r_list, trend_ids, dir_ids, cyc_list, evs_all)
    meta["cf_group_id"] = group_ids
    meta["cf_level"] = quad_levels
    return ts_all, np.array(caps_all, dtype=object), meta
