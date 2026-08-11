"""The movement maths, shared by the metrics stage and the pose stage.

Everything here works on one contiguous run of a track. Nothing in this module
may be handed samples that straddle a cut between kept segments - the caller
splits first. Differentiating across a splice invents accelerations that never
happened, and they are exactly the large ones.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:  # scipy gives a proper zero-phase Butterworth; the fallback is honest but blunter
    from scipy.signal import butter, filtfilt
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False

G = 9.81
RHO_AIR = 1.204  # kg/m^3 at 20 C


# ------------------------------------------------------------------ filtering

def lowpass(x: np.ndarray, fs: float, cutoff: float, order: int = 2) -> np.ndarray:
    """Zero-phase low-pass along axis 0.

    2 Hz is the usual choice for a football centroid: it keeps every real
    acceleration a human can produce and removes the box jitter that would
    otherwise read as 40 m/s^2 spikes.
    """
    x = np.asarray(x, float)
    if len(x) < 9 or fs <= 0:
        return x
    nyq = fs / 2.0
    wn = min(0.99, cutoff / nyq)
    if wn >= 0.99:
        return x
    if _HAVE_SCIPY:
        b, a = butter(order, wn, btype="low")
        pad = min(len(x) - 1, 3 * max(len(a), len(b)))
        return filtfilt(b, a, x, axis=0, padlen=pad)
    # Fallback: a Hann-weighted moving average of matched width, applied twice
    # forward and back so the phase still cancels.
    width = max(3, int(round(fs / max(1e-6, cutoff))) | 1)
    w = np.hanning(width)
    w /= w.sum()
    out = np.asarray(x, float).copy()
    for _ in range(2):
        pad = np.pad(out, ((width, width),) + ((0, 0),) * (out.ndim - 1), mode="edge")
        out = np.apply_along_axis(lambda c: np.convolve(c, w, mode="same"), 0, pad)[width:-width]
    return out


def derivative(x: np.ndarray, fs: float) -> np.ndarray:
    """Central differences with one-sided ends."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.zeros_like(x)
    d = np.empty_like(x)
    d[1:-1] = (x[2:] - x[:-2]) * (fs / 2.0)
    d[0] = (x[1] - x[0]) * fs
    d[-1] = (x[-1] - x[-2]) * fs
    return d


# --------------------------------------------------------------------- tracks

@dataclass
class Run:
    """One contiguous, uniformly sampled stretch of one track in pitch metres."""
    t: np.ndarray
    xy: np.ndarray
    fs: float
    seg: int

    @property
    def n(self) -> int:
        return len(self.t)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.n > 1 else 0.0


def runs_from_track(t: list[float], xy: np.ndarray, seg: list[int], *,
                    fs: float, max_gap_s: float = 0.5,
                    min_duration_s: float = 1.0) -> list[Run]:
    """Split a track into contiguous runs and resample each to a uniform grid.

    Breaks on a segment change or on a gap longer than `max_gap_s`. Detections
    arrive on an even grid already, but tracks drop frames, and interpolating
    over half a second of missing player is a defensible smoothing while
    interpolating over three seconds is fabrication.
    """
    t = np.asarray(t, float)
    xy = np.asarray(xy, float).reshape(-1, 2)
    seg = np.asarray(seg, int) if len(seg) == len(t) else np.zeros(len(t), int)
    if len(t) < 2:
        return []
    breaks = np.where((np.diff(t) > max_gap_s) | (np.diff(seg) != 0))[0] + 1
    out: list[Run] = []
    for chunk in np.split(np.arange(len(t)), breaks):
        if len(chunk) < 3:
            continue
        tt, pp = t[chunk], xy[chunk]
        good = np.isfinite(pp).all(axis=1)
        if good.sum() < 3:
            continue
        tt, pp = tt[good], pp[good]
        if tt[-1] - tt[0] < min_duration_s:
            continue
        grid = np.arange(tt[0], tt[-1] + 1e-9, 1.0 / fs)
        res = np.stack([np.interp(grid, tt, pp[:, 0]), np.interp(grid, tt, pp[:, 1])], axis=1)
        out.append(Run(t=grid, xy=res, fs=fs, seg=int(seg[chunk[0]])))
    return out


@dataclass
class Kinematics:
    run: Run
    xy: np.ndarray          # filtered position, metres
    v: np.ndarray           # speed, m/s
    vxy: np.ndarray         # velocity, m/s
    a: np.ndarray           # tangential acceleration, m/s^2
    heading: np.ndarray     # radians


def kinematics(run: Run, *, cutoff: float = 2.0) -> Kinematics:
    xy = lowpass(run.xy, run.fs, cutoff)
    vxy = derivative(xy, run.fs)
    v = np.hypot(vxy[:, 0], vxy[:, 1])
    a = derivative(lowpass(v, run.fs, cutoff), run.fs)
    heading = np.arctan2(vxy[:, 1], vxy[:, 0])
    return Kinematics(run=run, xy=xy, v=v, vxy=vxy, a=a, heading=heading)


# -------------------------------------------------------------------- efforts

@dataclass
class Effort:
    kind: str            # sprint | accel | decel | cod
    t0: float
    t1: float
    peak: float
    entry_v: float
    exit_v: float
    extra: dict

    @property
    def duration(self) -> float:
        return self.t1 - self.t0

    def as_dict(self) -> dict:
        return {"kind": self.kind, "t0": round(self.t0, 2), "t1": round(self.t1, 2),
                "peak": round(self.peak, 3), "entry_v": round(self.entry_v, 3),
                "exit_v": round(self.exit_v, 3), **self.extra}


def _runs_above(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_len:
        out.append((start, len(mask)))
    return out


def efforts(k: Kinematics, *, sprint_min: float = 5.5, accel_min: float = 2.0,
            decel_min: float = -2.5, hold_s: float = 0.4) -> list[Effort]:
    fs = k.run.fs
    hold = max(2, int(round(hold_s * fs)))
    t = k.run.t
    out: list[Effort] = []
    for kind, mask, sign in (
        ("sprint", k.v >= sprint_min, 1),
        ("accel", k.a >= accel_min, 1),
        ("decel", k.a <= decel_min, -1),
    ):
        for i, j in _runs_above(mask, hold):
            window = k.v[i:j] if kind == "sprint" else k.a[i:j]
            peak = float(window.max() if sign > 0 else window.min())
            out.append(Effort(kind=kind, t0=float(t[i]), t1=float(t[j - 1]),
                              peak=peak, entry_v=float(k.v[i]), exit_v=float(k.v[j - 1]),
                              extra={"distance_m": float(np.sum(
                                  np.hypot(*np.diff(k.xy[i:j], axis=0).T)))}))
    return out


def cod_events(k: Kinematics, *, min_angle_deg: float = 45.0, min_entry_v: float = 3.0,
               window_s: float = 0.8) -> list[Effort]:
    """Changes of direction.

    A turn is a heading change of at least `min_angle_deg` accumulated inside
    `window_s`, entered above `min_entry_v`. The quantities that matter for
    training are how much speed the turn costs, how long it takes, and whether
    the cost is the same to both sides.
    """
    fs = k.run.fs
    w = max(2, int(round(window_s * fs)))
    t, v, h = k.run.t, k.v, np.unwrap(k.heading)
    out: list[Effort] = []
    i = 0
    while i + w < len(t):
        if v[i] < min_entry_v:
            i += 1
            continue
        turn = h[i + w] - h[i]
        deg = math.degrees(turn)
        if abs(deg) < min_angle_deg:
            i += 1
            continue
        j = i + w
        seg_v = v[i:j + 1]
        exit_v = float(v[j])
        entry_v = float(v[i])
        loss = 1.0 - (exit_v / entry_v) if entry_v > 1e-6 else 0.0
        path = float(np.sum(np.hypot(*np.diff(k.xy[i:j + 1], axis=0).T)))
        # What the same path length would have cost in a straight line at the
        # entry speed. The difference is the deficit the literature calls COD.
        linear_t = path / entry_v if entry_v > 1e-6 else 0.0
        out.append(Effort(kind="cod", t0=float(t[i]), t1=float(t[j]),
                          peak=abs(deg), entry_v=entry_v, exit_v=exit_v,
                          extra={"angle_deg": round(deg, 1),
                                 "side": "left" if deg > 0 else "right",
                                 "speed_loss": round(loss, 4),
                                 "min_v": round(float(seg_v.min()), 3),
                                 "path_m": round(path, 2),
                                 "deficit_s": round(float(t[j] - t[i]) - linear_t, 3)}))
        i = j  # turns do not overlap
    return out


# ------------------------------------------------------- sprint force-velocity

def fit_sprint(t: np.ndarray, v: np.ndarray) -> dict | None:
    """Fit v(t) = vmax * (1 - exp(-t/tau)) to an acceleration from near rest.

    Two parameters, so two-line grid plus refinement is both faster and more
    robust than a general optimiser on a noisy 20-sample window.
    """
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    if len(t) < 8:
        return None
    t = t - t[0]
    vmax_hi = float(v.max())
    if vmax_hi < 3.0:
        return None
    best = None
    for vmax in np.linspace(vmax_hi * 0.9, vmax_hi * 1.35, 24):
        for tau in np.linspace(0.5, 2.5, 41):
            pred = vmax * (1.0 - np.exp(-t / tau))
            rmse = float(np.sqrt(np.mean((pred - v) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, float(vmax), float(tau))
    if best is None:
        return None
    rmse, vmax, tau = best
    ss_res = float(np.sum((v - vmax * (1 - np.exp(-t / tau))) ** 2))
    ss_tot = float(np.sum((v - v.mean()) ** 2))
    return {"v_max": vmax, "tau": tau, "rmse": rmse,
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0,
            "n": int(len(t)), "duration_s": float(t[-1])}


def fv_profile(v_max: float, tau: float, *, mass_kg: float = 78.0,
               height_m: float = 1.81) -> dict:
    """Samozino's macroscopic sprint force-velocity profile.

    From the two parameters of the velocity-time curve you get the horizontal
    force intercept, the velocity intercept, maximum power and the peak ratio of
    force. This is precisely the output the lab would otherwise buy a 1080
    Sprint or a radar for, so it is the natural bridge between what the footage
    can see and what the lab can confirm.

    Body mass and stature are not visible to a camera. They enter as modelled
    inputs and every quantity below inherits that tag.
    """
    if tau <= 1e-6 or v_max <= 0:
        return {}
    a0 = v_max / tau                       # theoretical maximum acceleration
    f0 = mass_kg * a0                      # N
    # Aerodynamic drag at top speed, so V0 is not silently absorbing it.
    area = 0.2025 * (height_m ** 0.725) * (mass_kg ** 0.425) * 0.266
    k_drag = 0.5 * RHO_AIR * area * 0.9
    f_air = k_drag * v_max ** 2
    v0 = v_max * (1.0 + f_air / max(1e-6, f0))
    p_max = f0 * v0 / 4.0
    # Peak ratio of force: horizontal share of total ground reaction at the
    # first step, where vertical support is body weight.
    rf_peak = 100.0 * a0 / math.hypot(a0, G)
    return {
        "a_max": a0,
        "f0_n": f0, "f0": f0 / mass_kg,
        "v0": v0,
        "p_max_w": p_max, "p_max": p_max / mass_kg,
        "rf_peak": rf_peak,
        "drag_n": f_air,
        "mass_kg": mass_kg, "height_m": height_m,
    }


def decel_capacity(braking: list[Effort]) -> dict:
    """Braking rate against the speed it was entered at.

    A player who brakes hard from 4 m/s and cannot brake at all from 8 m/s is a
    different training problem from one who is uniformly weak, and the slope is
    what separates them.
    """
    pts = [(e.entry_v, abs(e.peak)) for e in braking if e.entry_v > 1.5]
    if len(pts) < 5:
        return {"ok": False, "n": len(pts)}
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    slope, intercept = np.polyfit(x, y, 1)
    best = float(np.percentile(y, 95))
    mean = float(y.mean())
    return {"ok": True, "n": len(pts), "slope": float(slope),
            "intercept": float(intercept), "peak": float(y.max()),
            "deficit_pct": 100.0 * (1.0 - mean / best) if best > 1e-6 else 0.0}


def ellipse_area(xy: np.ndarray, conf: float = 0.9) -> float:
    """Area of the confidence ellipse of a cloud of pitch positions."""
    xy = np.asarray(xy, float)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 10:
        return float("nan")
    cov = np.cov(xy.T)
    vals = np.linalg.eigvalsh(cov)
    vals = np.clip(vals, 0, None)
    chi2 = -2.0 * math.log(1.0 - conf)
    return float(math.pi * chi2 * math.sqrt(vals[0] * vals[1]))
