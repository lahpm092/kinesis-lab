"""The metric catalogue and the provenance rule.

One vocabulary shared by the stages, the store and the UI. If a stage wants to
publish a number, its key lives here, and it carries where the number came
from. A metric that is not in this table does not reach the operator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

Provenance = Literal["measured", "derived", "modelled"]

PROVENANCE_MEANING = {
    "measured": "read off the footage",
    "derived": "computed from measured quantities by the stated formula",
    "modelled": "an assumption; a control the operator can move",
}


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    unit: str
    group: str
    provenance: Provenance
    formula: str = ""
    source: str = ""
    higher_is_better: bool | None = True
    # Population reference for a senior male outfield footballer, used only to
    # turn a raw number into a percentile band on screen and to find deficits.
    # (low, mid, high) - roughly the 20th, 50th and 90th percentile.
    reference: tuple[float, float, float] | None = None
    # Hard plausibility bounds. Not a percentile: the edge of what a human body
    # can do, set wide enough that a genuine world record passes. A value
    # outside them is not a remarkable athlete, it is a broken calibration - and
    # since the single largest error source is a scale recovered from apparent
    # player height, that error lands squarely on speed and acceleration. Such a
    # value is published as null with the reason, never as a measurement.
    limits: tuple[float, float] | None = None


def _m(*args, **kwargs) -> Metric:
    return Metric(*args, **kwargs)


# --------------------------------------------------------------------------
# Locomotor qualities. These are the four the lab is asked to model, plus the
# supporting terms that make them interpretable.
# --------------------------------------------------------------------------
LOCOMOTOR: list[Metric] = [
    _m("v_max", "Maximum speed", "m/s", "speed", "measured",
       formula="99th percentile of the low-pass filtered centroid speed in pitch metres",
       source="Buchheit et al. 2014, Int J Sports Med",
       reference=(7.4, 8.2, 9.1),
       limits=(2.0, 12.5)),
    _m("v_max_kmh", "Maximum speed", "km/h", "speed", "derived",
       formula="v_max x 3.6", reference=(26.6, 29.5, 32.8),
       limits=(7.0, 45.0)),
    _m("tau", "Acceleration time constant", "s", "acceleration", "derived",
       formula="least-squares fit of v(t) = v_max * (1 - exp(-t/tau)) to the best sprint",
       source="Samozino et al. 2016, Scand J Med Sci Sports",
       higher_is_better=False, reference=(1.55, 1.30, 1.05),
       limits=(0.4, 4.0)),
    _m("a_max", "Theoretical maximum acceleration", "m/s^2", "acceleration", "derived",
       formula="v_max / tau", reference=(5.4, 6.4, 8.0),
       limits=(1.5, 12.0)),
    _m("a_peak", "Peak measured acceleration", "m/s^2", "acceleration", "measured",
       formula=("maximum of the first derivative of the 2 Hz filtered speed. Reads "
                "roughly 15-25 percent below a_max by construction: the filter that "
                "keeps box jitter from becoming acceleration also clips the first "
                "tenth of a second of a sprint, which is where the peak lives"),
       reference=(3.5, 4.5, 6.0),
       limits=(0.5, 11.0)),
    _m("f0", "Horizontal force intercept", "N/kg", "acceleration", "derived",
       formula="F0 = m * v_max / tau, reported per kg; body mass is modelled",
       source="Samozino sprint force-velocity profile",
       reference=(6.5, 7.6, 9.0),
       limits=(2.0, 13.0)),
    _m("v0", "Velocity intercept", "m/s", "acceleration", "derived",
       formula="V0 = v_max corrected for aerodynamic drag",
       reference=(8.0, 8.8, 9.6),
       limits=(3.0, 13.5)),
    _m("p_max", "Maximum horizontal power", "W/kg", "acceleration", "derived",
       formula="P_max = F0 * V0 / 4", reference=(14.0, 18.0, 23.0),
       limits=(3.0, 35.0)),
    _m("rf_peak", "Peak ratio of force", "%", "acceleration", "derived",
       formula="horizontal share of the ground reaction force at the first step",
       source="Morin et al. 2011", reference=(38.0, 45.0, 52.0),
       limits=(10.0, 75.0)),
    _m("d_peak", "Peak deceleration", "m/s^2", "deceleration", "measured",
       formula="minimum of the filtered first derivative of speed",
       higher_is_better=False, reference=(-3.5, -4.6, -6.2),
       limits=(-12.0, -0.5)),
    _m("d_capacity", "Deceleration capacity", "m/s^2 per m/s", "deceleration", "derived",
       formula="slope of |peak deceleration| against entry speed over all braking efforts",
       source="Harper et al. 2022, Sports Med", reference=(0.35, 0.52, 0.72),
       limits=(0.05, 1.5)),
    _m("d_deficit", "Deceleration deficit", "%", "deceleration", "derived",
       formula="1 - (mean braking rate / best braking rate) across efforts, per entry-speed band",
       higher_is_better=False, reference=(28.0, 18.0, 9.0),
       limits=(0.0, 95.0)),
    _m("cod_deficit", "Change-of-direction deficit", "s", "cod", "derived",
       formula="turn completion time minus the linear time over the same path length",
       source="Nimphius et al. 2016, J Strength Cond Res",
       higher_is_better=False, reference=(0.75, 0.55, 0.35),
       limits=(0.0, 3.0)),
    _m("cod_speed_loss", "Speed lost through the turn", "%", "cod", "derived",
       formula="1 - exit speed / entry speed, averaged over turns of 90 deg or more",
       higher_is_better=False, reference=(55.0, 42.0, 30.0),
       limits=(0.0, 100.0)),
    _m("cod_asymmetry", "Turn-side asymmetry", "%", "cod", "derived",
       formula="|left - right| / max(left, right) on speed lost through the turn",
       higher_is_better=False, reference=(18.0, 10.0, 4.0),
       limits=(0.0, 100.0)),
    _m("cod_count_p90", "Turns per 90", "count", "cod", "derived",
       formula="change-of-direction events above the angle threshold, scaled to 90 minutes",
       reference=(180.0, 260.0, 360.0),
       limits=(0.0, 1500.0)),
]

# --------------------------------------------------------------------------
# Volume and load. Scaled to 90 minutes so short observations stay comparable,
# with the observed minutes always published alongside.
# --------------------------------------------------------------------------
LOAD: list[Metric] = [
    _m("obs_minutes", "Observed minutes", "min", "load", "measured",
       formula="live-play seconds in which this player carried a track"),
    _m("distance_p90", "Distance", "m", "load", "derived",
       formula="path length in pitch metres, scaled to 90 minutes", reference=(9000, 10500, 12000),
       limits=(1000.0, 20000.0)),
    _m("hsr_p90", "High-speed running", "m", "load", "derived",
       formula="distance above 5.5 m/s, scaled to 90 minutes", reference=(500, 900, 1400),
       limits=(0.0, 5000.0)),
    _m("sprint_p90", "Sprint distance", "m", "load", "derived",
       formula="distance above 7.0 m/s, scaled to 90 minutes", reference=(150, 300, 520),
       limits=(0.0, 3000.0)),
    _m("accel_p90", "Accelerations", "count", "load", "derived",
       formula="efforts above 2 m/s^2 held 0.4 s, scaled to 90 minutes", reference=(30, 50, 80),
       limits=(0.0, 400.0)),
    _m("decel_p90", "Decelerations", "count", "load", "derived",
       formula="efforts below -2.5 m/s^2 held 0.4 s, scaled to 90 minutes", reference=(30, 48, 78),
       limits=(0.0, 400.0)),
    _m("mech_load_p90", "Mechanical load", "au", "load", "derived",
       formula="integral of |acceleration| over time, scaled to 90 minutes"),
]

# --------------------------------------------------------------------------
# Biomechanics from the skeleton. Joint angles and angular velocities, plus the
# gait terms that explain a speed or acceleration ceiling.
# --------------------------------------------------------------------------
BIOMECH: list[Metric] = [
    _m("stride_freq", "Stride frequency at top speed", "Hz", "gait", "measured",
       formula="dominant frequency of the ankle separation signal over the fastest run",
       reference=(4.0, 4.4, 4.8),
       limits=(1.5, 6.0)),
    _m("stride_len", "Stride length at top speed", "m", "gait", "derived",
       formula="v_max / stride frequency", reference=(1.9, 2.1, 2.4),
       limits=(0.6, 3.2)),
    _m("contact_ratio", "Ground contact ratio", "%", "gait", "derived",
       formula="share of the stride cycle with an ankle below the vertical velocity threshold",
       higher_is_better=False, reference=(28.0, 22.0, 17.0),
       limits=(5.0, 60.0)),
    _m("trunk_lean_accel", "Trunk lean during acceleration", "deg", "posture", "measured",
       formula="angle of the shoulder-hip axis from vertical over the first 10 m of a sprint",
       reference=(30.0, 42.0, 52.0),
       limits=(0.0, 75.0)),
    _m("trunk_lean_max", "Trunk lean at top speed", "deg", "posture", "measured",
       formula="angle of the shoulder-hip axis from vertical while above 90% of v_max",
       higher_is_better=False, reference=(14.0, 8.0, 4.0),
       limits=(0.0, 45.0)),
    _m("knee_flex_swing", "Peak knee flexion in swing", "deg", "joint", "measured",
       formula="maximum hip-knee-ankle angle through the swing phase", reference=(105.0, 122.0, 138.0),
       limits=(40.0, 172.0)),
    _m("knee_ext_vel", "Peak knee extension velocity", "deg/s", "joint", "measured",
       formula="maximum first derivative of the knee angle, filtered at 12 Hz",
       reference=(620.0, 810.0, 1010.0),
       limits=(50.0, 1500.0)),
    _m("hip_ext_vel", "Peak hip extension velocity", "deg/s", "joint", "measured",
       formula="maximum first derivative of the hip angle, filtered at 12 Hz",
       reference=(430.0, 560.0, 700.0),
       limits=(30.0, 1200.0)),
    _m("hip_rom", "Hip range of motion in sprint", "deg", "joint", "measured",
       formula="peak flexion minus peak extension of the hip through a stride",
       reference=(78.0, 92.0, 108.0),
       limits=(20.0, 150.0)),
    _m("knee_valgus_cod", "Knee valgus at plant", "deg", "joint", "measured",
       formula="frontal-plane knee deviation at the plant step of a turn, camera-plane estimate",
       higher_is_better=False, reference=(14.0, 8.0, 3.0),
       limits=(0.0, 45.0)),
    _m("plant_shin_angle", "Plant shin angle in the turn", "deg", "joint", "measured",
       formula="knee-ankle axis from vertical at the plant step of a change of direction",
       reference=(22.0, 32.0, 42.0),
       limits=(0.0, 70.0)),
    _m("gait_asymmetry", "Left-right gait asymmetry", "%", "joint", "derived",
       formula="mean |left - right| / max over knee and hip range of motion",
       higher_is_better=False, reference=(12.0, 7.0, 3.0),
       limits=(0.0, 60.0)),
]

# --------------------------------------------------------------------------
# Spatial behaviour. Relative positions and velocities, the affordance terms.
# --------------------------------------------------------------------------
SPATIAL: list[Metric] = [
    _m("nn_dist_mean", "Mean distance to nearest opponent", "m", "spatial", "derived",
       formula="mean over frames of the distance to the closest player of the other team",
       higher_is_better=None, reference=(4.0, 6.5, 9.0),
       limits=(0.3, 60.0)),
    _m("approach_speed_p95", "Closing speed on opponents", "m/s", "spatial", "derived",
       formula="95th percentile of the negative rate of change of nearest-opponent distance",
       reference=(3.0, 4.2, 5.6),
       limits=(0.0, 20.0)),
    _m("space_gain_p90", "Space created", "m per 90", "spatial", "derived",
       formula="integral of positive nearest-opponent separation rate, scaled to 90 minutes"),
    _m("pitch_area", "Area covered", "m^2", "spatial", "derived",
       formula="area of the 90% confidence ellipse of pitch positions"),
    _m("teammate_spread", "Mean distance to own line", "m", "spatial", "derived",
       formula="mean distance to the centroid of the three nearest teammates",
       higher_is_better=None),
]

CATALOGUE: dict[str, Metric] = {
    m.key: m for m in LOCOMOTOR + LOAD + BIOMECH + SPATIAL
}

GROUPS = ["speed", "acceleration", "deceleration", "cod", "load", "gait", "posture", "joint", "spatial"]

GROUP_LABELS = {
    "speed": "Speed",
    "acceleration": "Acceleration",
    "deceleration": "Deceleration",
    "cod": "Change of direction",
    "load": "Volume and load",
    "gait": "Gait",
    "posture": "Posture",
    "joint": "Joint kinematics",
    "spatial": "Spatial behaviour",
}


def value(key: str, v: Any, provenance: Provenance | None = None, note: str = "") -> dict:
    """Package a number the way the store and the UI expect it.

    A value outside the metric's plausibility limits is turned into a null with
    the reason. A camera cannot see a 31 m/s^2 acceleration because a human
    cannot produce one; what it has actually seen is a calibration error, and
    printing the number would launder that error into a measurement.
    """
    metric = CATALOGUE.get(key)
    if metric is None:
        raise KeyError(f"{key} is not in the metric catalogue")
    out: dict[str, Any] = {
        "v": None if v is None else (round(float(v), 4) if isinstance(v, (int, float)) else v),
        "u": metric.unit,
        "p": provenance or metric.provenance,
    }
    if note:
        out["n"] = note
    if metric.limits and isinstance(out["v"], (int, float)):
        lo, hi = metric.limits
        if not (lo <= out["v"] <= hi):
            out = {
                "v": None, "u": metric.unit, "p": provenance or metric.provenance,
                "n": (f"withheld: {out['v']:g} {metric.unit} is outside the "
                      f"plausible range {lo:g} to {hi:g}, which points at the "
                      f"calibration rather than the player"),
                "rejected": out["v"],
            }
    return out


def band(key: str, v: float | None) -> str | None:
    """Where a value sits against the population reference: low / mid / high.

    Returns None when there is no reference or no value, which the UI prints as
    a blank rather than a guess.
    """
    metric = CATALOGUE.get(key)
    if metric is None or metric.reference is None or v is None:
        return None
    low, mid, high = metric.reference
    ascending = high >= low
    if ascending:
        if v < low:
            return "low"
        return "high" if v >= high else "mid"
    if v > low:
        return "low"
    return "high" if v <= high else "mid"


def catalogue_json() -> list[dict]:
    out = []
    for m in CATALOGUE.values():
        d = asdict(m)
        d["reference"] = list(m.reference) if m.reference else None
        d["limits"] = list(m.limits) if m.limits else None
        out.append(d)
    return out
