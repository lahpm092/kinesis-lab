#!/usr/bin/env python
"""Checks that do not need footage, a GPU or a network.

Synthetic movement with known answers goes in; the measured answer has to come
back. This is the only way to know the metric engine is right, because on real
footage there is nothing to check it against.

    python tests/selftest.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lab import detect, kinematics as kin, schema  # noqa: E402
from lab.stages import s03_calibrate, s08_finance, s09_training  # noqa: E402

PASS, FAIL = 0, 0


def check(name: str, got, want, tol=None):
    global PASS, FAIL
    if tol is None:
        ok = got == want
        detail = f"{got!r} == {want!r}"
    else:
        ok = got is not None and abs(got - want) <= tol
        detail = f"{got:.4g} vs {want:.4g} (+-{tol:g})" if got is not None else "None"
    print(("  ok   " if ok else "  FAIL ") + f"{name}: {detail}")
    if ok:
        PASS += 1
    else:
        FAIL += 1
    return ok


def truth(name: str, cond, detail=""):
    global PASS, FAIL
    print(("  ok   " if cond else "  FAIL ") + name + (f": {detail}" if detail else ""))
    if cond:
        PASS += 1
    else:
        FAIL += 1


# --------------------------------------------------------------------------
def synth_sprint(v_max=8.4, tau=1.25, fs=12.5, duration=8.0, noise=0.0, seed=1):
    """A player accelerating along x by the mono-exponential model."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1.0 / fs)
    x = v_max * (t + tau * (np.exp(-t / tau) - 1.0))
    xy = np.stack([x, np.zeros_like(x)], axis=1)
    if noise:
        xy = xy + rng.normal(0, noise, xy.shape)
    return t, xy


def test_kinematics():
    print("\nkinematics")
    v_max, tau = 8.4, 1.25
    t, xy = synth_sprint(v_max, tau)
    run = kin.Run(t=t, xy=xy, fs=12.5, seg=0)
    k = kin.kinematics(run, cutoff=2.0)
    check("top speed recovered", float(k.v.max()), v_max, 0.25)
    # a_peak is measured off a 2 Hz filtered speed trace and the acceleration of
    # a sprint is steepest in its first tenth of a second, so the filter must
    # attenuate it. That is why the catalogue publishes a_peak (measured) and
    # a_max (derived from the time constant) as two different numbers.
    a_peak, a_max = float(k.a.max()), v_max / tau
    truth("measured peak acceleration sits below the theoretical maximum",
          a_peak < a_max, f"{a_peak:.2f} < {a_max:.2f} m/s^2")
    truth("and is within 30 percent of it",
          a_peak > 0.70 * a_max, f"{100 * a_peak / a_max:.0f}%")

    fit = kin.fit_sprint(t, k.v)
    truth("sprint fit converged", fit is not None)
    if fit:
        check("fitted v_max", fit["v_max"], v_max, 0.35)
        check("fitted tau", fit["tau"], tau, 0.25)
        truth("fit r2 above 0.98", fit["r2"] > 0.98, f"{fit['r2']:.4f}")

    # Noise must not manufacture acceleration.
    t2, xy2 = synth_sprint(noise=0.08, seed=7)
    k2 = kin.kinematics(kin.Run(t=t2, xy=xy2, fs=12.5, seg=0), cutoff=2.0)
    truth("8 cm of position noise does not invent >12 m/s^2",
          float(k2.a.max()) < 12.0, f"{k2.a.max():.2f} m/s^2")

    fv = kin.fv_profile(v_max, tau, mass_kg=78.0, height_m=1.81)
    check("F0 per kg", fv["f0"], v_max / tau, 0.05)
    truth("V0 exceeds v_max once drag is paid", fv["v0"] > v_max, f"{fv['v0']:.2f}")
    truth("peak ratio of force in a plausible band",
          40 < fv["rf_peak"] < 60, f"{fv['rf_peak']:.1f}%")


def test_cod():
    print("\nchange of direction")
    fs = 12.5
    t = np.arange(0, 6.0, 1.0 / fs)
    # 5 m/s straight, then a 90 degree left turn at t = 3 s.
    xy = []
    p = np.array([0.0, 0.0])
    for tt in t:
        v = np.array([5.0, 0.0]) if tt < 3.0 else np.array([0.0, 5.0])
        p = p + v / fs
        xy.append(p.copy())
    k = kin.kinematics(kin.Run(t=t, xy=np.array(xy), fs=fs, seg=0), cutoff=3.0)
    events = kin.cod_events(k, min_angle_deg=45.0, min_entry_v=3.0)
    truth("a 90 degree turn is detected", len(events) >= 1, f"{len(events)} events")
    if events:
        e = max(events, key=lambda e: abs(e.extra["angle_deg"]))
        truth("turn angle near 90 degrees", 60 <= abs(e.extra["angle_deg"]) <= 120,
              f"{e.extra['angle_deg']:.0f} deg")
        truth("turn side is reported", e.extra["side"] in ("left", "right"),
              e.extra["side"])

    straight = kin.Run(t=t, xy=np.stack([5.0 * t, np.zeros_like(t)], axis=1), fs=fs, seg=0)
    ks = kin.kinematics(straight, cutoff=3.0)
    check("no turns in a straight run", len(kin.cod_events(ks)), 0)


def test_runs_split():
    print("\nrun splitting")
    t = list(np.arange(0, 2, 0.08)) + list(np.arange(5, 7, 0.08))
    xy = np.stack([np.arange(len(t), dtype=float), np.zeros(len(t))], axis=1)
    seg = [0] * len(t)
    runs = kin.runs_from_track(t, xy, seg, fs=12.5, max_gap_s=0.5)
    check("a 3 s gap splits the track", len(runs), 2)

    seg2 = [0] * (len(t) // 2) + [1] * (len(t) - len(t) // 2)
    t2 = list(np.arange(0, len(t) * 0.08, 0.08))[:len(t)]
    runs2 = kin.runs_from_track(t2, xy, seg2, fs=12.5)
    truth("a segment boundary splits the track even with no time gap",
          len(runs2) == 2, f"{len(runs2)} runs")


def test_tracker():
    print("\ntracker")
    tr = detect.Tracker(iou_gate=0.3, max_misses=8, min_hits=3)
    for i in range(40):
        t = i * 0.08
        a = (10 + i * 4, 100, 40 + i * 4, 200)
        b = (500 - i * 4, 100, 530 - i * 4, 200)
        dets = [(a, 0.9, "player"), (b, 0.9, "player")]
        if i in (11, 12):          # two dropped frames on one of them
            dets = dets[:1]
        tr.update(t, dets, seg=0)
    tracks = tr.finish()
    players = [x for x in tracks if x.cls == "player"]
    check("two crossing players stay two tracks", len(players), 2)
    truth("neither track was cut by the two missed frames",
          all(len(p.t) >= 30 for p in players), str([len(p.t) for p in players]))

    tr2 = detect.Tracker()
    for i in range(20):
        tr2.update(i * 0.08, [((10, 10, 40, 90), 0.9, "player")], seg=0)
    for i in range(20):
        tr2.update(1.6 + i * 0.08, [((10, 10, 40, 90), 0.9, "player")], seg=1)
    truth("a cut between segments retires the track",
          len([x for x in tr2.finish() if x.cls == "player"]) == 2)


def test_homography():
    print("\ncalibration")
    # Take known pitch landmarks, project them with a made-up camera, and see
    # whether the stage recovers the pitch coordinates.
    names = ["corner_tl", "corner_tr", "corner_bl", "corner_br",
             "halfway_top", "halfway_bottom", "centre_spot"]
    dst = np.array([s03_calibrate.LANDMARKS[n] for n in names], float)
    H_true = np.array([[12.0, 3.0, 960.0], [0.5, -9.0, 540.0], [0.0004, 0.0012, 1.0]])
    src = s03_calibrate.apply_h(np.linalg.inv(H_true), dst)
    H = s03_calibrate._homography(src, dst)
    back = s03_calibrate.apply_h(H, src)
    err = float(np.max(np.hypot(*(back - dst).T)))
    check("homography recovers the landmarks", err, 0.0, 0.01)
    held = s03_calibrate._score_holdout(src, dst)
    truth("held-out error is reported and small", held is not None and held < 0.05,
          f"{held}")

    # A camera looking at a plane: a player standing lower in the frame is
    # nearer, so their box is taller. Box height is linear in the foot row.
    rows = np.linspace(320.0, 760.0, 80)
    heights = 0.32 * rows - 60.0
    boxes = [(0.0, float(r - h), 30.0, float(r)) for r, h in zip(rows, heights)]
    scale = detect.stature_scale(boxes, stature_m=1.80)
    truth("stature scale fits", scale.get("ok"), str(scale.get("reason", "")))
    if scale.get("ok"):
        check("recovered slope", scale["slope"], 0.32, 0.02)
        truth("residual is tiny on a noiseless fit", scale["rms_height_px"] < 1.0,
              f"{scale['rms_height_px']} px")
    if scale.get("ok"):
        truth("metres per pixel falls as players get closer",
              detect.scale_at(scale, 320) > detect.scale_at(scale, 480))


def test_schema():
    print("\nschema")
    truth("every catalogue key is unique", len(schema.CATALOGUE) ==
          len(schema.LOCOMOTOR) + len(schema.LOAD) + len(schema.BIOMECH) + len(schema.SPATIAL))
    for m in schema.CATALOGUE.values():
        if m.reference:
            lo, mid, hi = m.reference
            assert (lo <= mid <= hi) or (lo >= mid >= hi), m.key
    truth("references are monotone", True)
    check("band of an elite top speed", schema.band("v_max", 9.4), "high")
    check("band of a slow top speed", schema.band("v_max", 6.9), "low")
    check("band of a long time constant (lower is better)", schema.band("tau", 1.7), "low")
    check("band of a short time constant", schema.band("tau", 1.0), "high")
    check("no band without a value", schema.band("v_max", None), None)
    v = schema.value("v_max", 8.31)
    check("value carries its unit", v["u"], "m/s")
    check("value carries its provenance", v["p"], "measured")

    # A broken calibration must not be laundered into a measurement.
    impossible = schema.value("a_peak", 31.09)
    check("an impossible acceleration is withheld", impossible["v"], None)
    truth("and the raw value is kept for diagnosis",
          impossible.get("rejected") == 31.09)
    truth("and the reason names the calibration",
          "calibration" in impossible.get("n", ""))
    check("a possible acceleration survives", schema.value("a_peak", 5.4)["v"], 5.4)
    check("an impossible braking rate is withheld", schema.value("d_peak", -25.5)["v"], None)
    check("a real braking rate survives", schema.value("d_peak", -5.5)["v"], -5.5)
    truth("every metric with a reference also has limits",
          all(m.limits for m in schema.CATALOGUE.values() if m.reference),
          str([m.key for m in schema.CATALOGUE.values() if m.reference and not m.limits]))
    truth("no limit excludes its own reference range",
          all(min(m.limits) <= min(m.reference) and max(m.reference) <= max(m.limits)
              for m in schema.CATALOGUE.values() if m.reference and m.limits),
          str([m.key for m in schema.CATALOGUE.values()
               if m.reference and m.limits
               and not (min(m.limits) <= min(m.reference) <= max(m.reference) <= max(m.limits))]))


def _profile(**over):
    metrics = {}
    base = {"v_max": 8.6, "a_max": 6.6, "f0": 7.8, "d_capacity": 0.55,
            "cod_deficit": 0.50, "cod_speed_loss": 40.0, "hsr_p90": 950.0,
            "sprint_p90": 320.0, "gait_asymmetry": 6.0, "cod_asymmetry": 9.0,
            "d_deficit": 17.0, "contact_ratio": 21.0, "stride_freq": 4.4,
            "trunk_lean_max": 8.0, "approach_speed_p90": None}
    base.update(over)
    for k, v in base.items():
        if k in schema.CATALOGUE and v is not None:
            metrics[k] = schema.value(k, v)
    return {"id": "test", "display": "Test Player", "position": "winger",
            "age": 24.0, "mass_kg": 78.0, "height_cm": 181,
            "observed_minutes": 300.0, "metrics": metrics,
            "confidence": {"level": "high", "why": "synthetic"},
            "matches": [{"match_id": "x", "minutes": 300.0}]}


def test_finance():
    print("\nvaluation")
    good = s08_finance.value_player(_profile())
    weak = s08_finance.value_player(_profile(v_max=7.2, a_max=5.2, f0=6.6,
                                             d_capacity=0.36, cod_deficit=0.72,
                                             cod_speed_loss=54.0, hsr_p90=520.0,
                                             sprint_p90=160.0))
    truth("a better physical profile prices higher",
          good["value_eur"] > weak["value_eur"],
          f"{good['value_eur']:,} vs {weak['value_eur']:,}")
    truth("the physical index moves with the metrics",
          good["index"]["index"] > weak["index"]["index"],
          f"{good['index']['index']} vs {weak['index']['index']}")

    young = s08_finance.value_player(_profile() | {"age": 21.0})
    old = s08_finance.value_player(_profile() | {"age": 33.0})
    truth("age curve prices a 21 year old above a 33 year old",
          young["value_eur"] > old["value_eur"],
          f"{young['value_eur']:,} vs {old['value_eur']:,}")

    blind = s08_finance.value_player({"id": "b", "metrics": {}, "confidence": {}})
    check("no measurable input means no price", blind["value_eur"], None)
    truth("and it says why", bool(blind.get("why")), blind.get("why", ""))

    cost = s08_finance.lab_cost()
    truth("the equipment catalogue is priced", cost["capex_usd"] > 0,
          f"${cost['capex_usd']:,} capex, ${cost['subscription_usd_pa']:,}/yr")
    one_vald = s08_finance.lab_cost(required=["vald_forcedecks"])
    five_vald = s08_finance.lab_cost(required=[
        "vald_forcedecks", "vald_forceframe", "vald_nordbord", "vald_groinbar",
        "vald_dynamo"])
    check("the VALD platform is not counted five times",
          five_vald["subscription_usd_pa"], one_vald["subscription_usd_pa"])


def test_training():
    print("\ntraining")
    slow = _profile(v_max=7.0, stride_freq=3.9, trunk_lean_max=15.0)
    plan = s09_training.plan_for(slow)
    truth("a plan is produced", bool(plan["protocols"]) or bool(plan["blocked"]))
    qualities = {p["quality"] for p in plan["protocols"] + plan["blocked"]}
    truth("a slow player gets maximum speed work", "max_speed" in qualities,
          str(sorted(qualities)))

    braker = _profile(d_capacity=0.30, d_deficit=32.0, v_max=8.9)
    plan2 = s09_training.plan_for(braker)
    q2 = {p["quality"] for p in plan2["protocols"] + plan2["blocked"]}
    truth("a poor braker gets deceleration work", "deceleration" in q2, str(sorted(q2)))

    truth("readiness monitoring is always in the plan",
          any(p["id"] == "readiness_gate" for p in plan["protocols"] + plan["blocked"]))
    truth("every protocol names the equipment that confirms it",
          all(p["confirm_with"] for p in plan["protocols"] + plan["blocked"]))
    truth("every protocol carries a citation",
          all(p["citation"] for p in plan["protocols"] + plan["blocked"]))
    truth("targets move in the improving direction",
          all(_improving(t) for t in plan["targets"]),
          f"{len(plan['targets'])} targets")

    up = s08_finance.uplift(slow, plan)
    truth("the plan's modelled uplift is positive",
          up["uplift_eur"] is not None and up["uplift_eur"] > 0, str(up.get("uplift_eur")))
    truth("caveats are always present", len(plan["caveat"]) > 0)

    days = {d["day"] for d in plan["week"] if d["items"]}
    truth("max speed work is not scheduled the day before a match",
          not any(i["quality"] == "max_speed"
                  for d in plan["week"] if d["day"] in ("MD-1", "MD")
                  for i in d["items"]), str(sorted(days)))


def _improving(t: dict) -> bool:
    m = schema.CATALOGUE[t["metric"]]
    lo, mid, hi = m.reference
    return (t["target_value"] >= t["current_value"]) if hi >= lo else \
        (t["target_value"] <= t["current_value"])


def main() -> int:
    for fn in (test_schema, test_kinematics, test_cod, test_runs_split, test_tracker,
               test_homography, test_finance, test_training):
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
