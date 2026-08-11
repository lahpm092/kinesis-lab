"""Stage 06 - the measurements.

Everything the catalogue publishes for one match, per person, with the tag that
says where it came from. Three sources feed it:

  tracks + calibration  speed, acceleration, deceleration, change of direction,
                        volume, and spatial behaviour
  skeletons             joint angles and angular velocities, gait, posture
  lookup                stature and mass, which the force-velocity profile needs
                        and no camera can see

A metric that the footage cannot support is written as null with a reason, not
omitted and not estimated. A 30-second look at a player does not produce a
maximum speed, and saying so is the whole point of the stage.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .. import kinematics as kin
from .. import schema, store
from ..config import CFG
from . import s03_calibrate, s04_pose

MIN_OBS_S = {          # below this many observed seconds, the metric is withheld
    "v_max": 120.0,
    "tau": 60.0,
    "d_capacity": 120.0,
    "cod_deficit": 90.0,
    "distance_p90": 300.0,
}


def _null(key: str, why: str) -> dict:
    d = schema.value(key, None)
    d["n"] = why
    return d


def run(mid: str, *, on_progress=None) -> dict:
    seg = store.get_stage(mid, "segment")
    cal = store.get_stage(mid, "calibrate")
    ident = store.get_stage(mid, "identify")
    pose = store.get_stage(mid, "pose") or {"poses": [], "windows": []}
    if not (seg and cal and ident):
        raise RuntimeError("segment, calibrate and identify must run before metrics")

    proj = s03_calibrate.Projector(cal)
    if not proj.ok:
        raise RuntimeError(f"calibration unusable: {cal.get('error') or cal.get('note')}")
    prov_pos: schema.Provenance = "measured" if proj.absolute else "modelled"

    tracks = {t["id"]: t for t in seg["tracks"]}
    fs = seg["fps"]
    pitch_cache: dict[int, np.ndarray] = {}
    for tid, tr in tracks.items():
        b = np.array(tr["box"], float)
        feet = np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], axis=1)
        pitch_cache[tid] = proj.to_pitch(feet)

    team_of = {}
    for person in ident["people"]:
        for tid in person["tracks"]:
            team_of[tid] = person["team"]
    world = _world(tracks, pitch_cache, team_of)

    people_out = []
    for i, person in enumerate(ident["people"]):
        people_out.append(_person(mid, person, tracks, pitch_cache, world, pose,
                                  fs=fs, prov_pos=prov_pos))
        if on_progress:
            on_progress(i + 1, len(ident["people"]))

    payload = {
        "match_id": mid,
        "calibration": {"method": cal.get("method"), "provenance": cal.get("provenance"),
                        "error_m": proj.error_m(), "absolute": proj.absolute},
        "tuning": CFG.tuning.as_dict(),
        "n_people": len(people_out),
        "people": people_out,
    }
    store.put_stage(mid, "metrics", payload)
    return payload


def _world(tracks: dict, pitch: dict, team_of: dict) -> dict:
    """Positions of everyone, indexed by rounded time, for the spatial metrics."""
    frames: dict[float, list[tuple[int, str, float, float]]] = defaultdict(list)
    for tid, tr in tracks.items():
        xy = pitch[tid]
        team = team_of.get(tid, "?")
        for k, t in enumerate(tr["t"]):
            p = xy[k]
            if np.isfinite(p).all():
                frames[round(t, 2)].append((tid, team, float(p[0]), float(p[1])))
    return frames


def _person(mid: str, person: dict, tracks: dict, pitch: dict, world: dict,
            pose: dict, *, fs: float, prov_pos: schema.Provenance) -> dict:
    tune = CFG.tuning
    runs: list[kin.Run] = []
    for tid in person["tracks"]:
        tr = tracks.get(tid)
        if tr is None:
            continue
        runs.extend(kin.runs_from_track(tr["t"], pitch[tid], tr.get("seg", []), fs=fs))

    obs_s = sum(r.duration for r in runs)
    out: dict = {
        "key": person["key"], "team": person.get("team"), "number": person.get("number"),
        "name": person.get("name"), "tracks": person["tracks"],
        "position": person.get("position"),
        "photo": person.get("photo"),
        "age": person.get("age"), "height_cm": person.get("height_cm"),
        "mass_kg": person.get("mass_kg"),
        "metrics": {}, "efforts": {}, "notes": [],
    }
    M = out["metrics"]
    M["obs_minutes"] = schema.value("obs_minutes", obs_s / 60.0)
    if obs_s < 20.0:
        out["notes"].append(f"only {obs_s:.0f} s observed: nothing is published")
        return out

    ks = [kin.kinematics(r, cutoff=tune.smooth_hz) for r in runs if r.n > 8]
    if not ks:
        out["notes"].append("no usable continuous run")
        return out

    all_v = np.concatenate([k.v for k in ks])
    all_a = np.concatenate([k.a for k in ks])
    all_xy = np.concatenate([k.xy for k in ks])
    scale90 = (90.0 * 60.0) / obs_s

    # ---- speed
    if obs_s >= MIN_OBS_S["v_max"]:
        v_max = float(np.percentile(all_v, 99))
        M["v_max"] = schema.value("v_max", v_max, prov_pos)
        M["v_max_kmh"] = schema.value("v_max_kmh", v_max * 3.6)
    else:
        v_max = None
        why = (f"{obs_s / 60:.1f} min observed; a maximum speed needs "
               f"{MIN_OBS_S['v_max'] / 60:.0f} min to be a ceiling rather than a sample")
        M["v_max"] = _null("v_max", why)
        M["v_max_kmh"] = _null("v_max_kmh", why)

    # ---- efforts
    sprints, accels, decels, cods = [], [], [], []
    for k in ks:
        for e in kin.efforts(k, sprint_min=tune.sprint_min_speed,
                             accel_min=tune.accel_min, decel_min=tune.decel_min):
            {"sprint": sprints, "accel": accels, "decel": decels}[e.kind].append(e)
        cods.extend(kin.cod_events(k, min_angle_deg=tune.cod_min_angle,
                                   min_entry_v=tune.cod_min_entry))
    out["efforts"] = {"sprint": len(sprints), "accel": len(accels),
                      "decel": len(decels), "cod": len(cods)}

    # ---- acceleration and the force-velocity profile
    best = _best_acceleration(ks, tune)
    if best and obs_s >= MIN_OBS_S["tau"]:
        M["tau"] = schema.value("tau", best["tau"], note=f"r2 {best['r2']:.2f} over {best['n']} samples")
        M["a_max"] = schema.value("a_max", best["v_max"] / best["tau"])
        mass = out.get("mass_kg") or 78.0
        height = (out.get("height_cm") or 181.0) / 100.0
        modelled_body = out.get("mass_kg") is None
        fv = kin.fv_profile(best["v_max"], best["tau"], mass_kg=mass, height_m=height)
        body_note = ("body mass assumed at 78 kg" if modelled_body
                     else f"body mass {mass:.0f} kg from public source")
        for key, val in (("f0", fv.get("f0")), ("v0", fv.get("v0")),
                         ("p_max", fv.get("p_max")), ("rf_peak", fv.get("rf_peak"))):
            if val is not None:
                M[key] = schema.value(key, val,
                                      "modelled" if modelled_body else "derived",
                                      note=body_note)
        out["fv_profile"] = {k: (round(v, 3) if isinstance(v, float) else v)
                             for k, v in fv.items()}
        out["best_sprint"] = {k: round(v, 3) if isinstance(v, float) else v
                              for k, v in best.items()}
    else:
        why = "no acceleration from near rest long enough to fit the velocity-time curve"
        for key in ("tau", "a_max", "f0", "v0", "p_max", "rf_peak"):
            M[key] = _null(key, why)

    M["a_peak"] = schema.value("a_peak", float(np.percentile(all_a, 99.5)), prov_pos)

    # ---- deceleration
    M["d_peak"] = schema.value("d_peak", float(np.percentile(all_a, 0.5)), prov_pos)
    dc = kin.decel_capacity(decels)
    if dc.get("ok") and obs_s >= MIN_OBS_S["d_capacity"]:
        M["d_capacity"] = schema.value("d_capacity", dc["slope"],
                                       note=f"{dc['n']} braking efforts")
        M["d_deficit"] = schema.value("d_deficit", dc["deficit_pct"])
        out["decel_model"] = {k: round(v, 4) if isinstance(v, float) else v
                              for k, v in dc.items()}
    else:
        why = f"{dc.get('n', 0)} braking efforts observed; the slope needs at least 5"
        M["d_capacity"] = _null("d_capacity", why)
        M["d_deficit"] = _null("d_deficit", why)

    # ---- change of direction
    hard = [c for c in cods if abs(c.extra["angle_deg"]) >= 90.0]
    if len(cods) >= 8 and obs_s >= MIN_OBS_S["cod_deficit"]:
        M["cod_deficit"] = schema.value(
            "cod_deficit", float(np.median([c.extra["deficit_s"] for c in cods])),
            note=f"{len(cods)} turns")
        pool = hard or cods
        M["cod_speed_loss"] = schema.value(
            "cod_speed_loss", 100.0 * float(np.mean([c.extra["speed_loss"] for c in pool])),
            note=f"{len(pool)} turns of {'90' if hard else str(int(tune.cod_min_angle))} deg or more")
        left = [c.extra["speed_loss"] for c in cods if c.extra["side"] == "left"]
        right = [c.extra["speed_loss"] for c in cods if c.extra["side"] == "right"]
        if len(left) >= 3 and len(right) >= 3:
            l, r = float(np.mean(left)), float(np.mean(right))
            M["cod_asymmetry"] = schema.value(
                "cod_asymmetry", 100.0 * abs(l - r) / max(l, r, 1e-6),
                note=f"{len(left)} left, {len(right)} right")
        else:
            M["cod_asymmetry"] = _null("cod_asymmetry",
                                       f"{len(left)} left and {len(right)} right turns; "
                                       "three of each are needed")
        M["cod_count_p90"] = schema.value("cod_count_p90", len(cods) * scale90)
    else:
        why = f"{len(cods)} turns observed in {obs_s / 60:.1f} min; not enough for a rate"
        for key in ("cod_deficit", "cod_speed_loss", "cod_asymmetry", "cod_count_p90"):
            M[key] = _null(key, why)

    # ---- volume
    dist = sum(float(np.sum(np.hypot(*np.diff(k.xy, axis=0).T))) for k in ks)
    if obs_s >= MIN_OBS_S["distance_p90"]:
        M["distance_p90"] = schema.value("distance_p90", dist * scale90, prov_pos,
                                         note=f"scaled from {obs_s / 60:.1f} observed min")
        M["hsr_p90"] = schema.value("hsr_p90", _dist_above(ks, 5.5) * scale90)
        M["sprint_p90"] = schema.value("sprint_p90", _dist_above(ks, 7.0) * scale90)
        M["accel_p90"] = schema.value("accel_p90", len(accels) * scale90)
        M["decel_p90"] = schema.value("decel_p90", len(decels) * scale90)
        M["mech_load_p90"] = schema.value(
            "mech_load_p90", float(np.sum(np.abs(all_a)) / fs) * scale90)
    else:
        why = (f"{obs_s / 60:.1f} min observed; scaling that to 90 minutes would be "
               "extrapolation, not measurement")
        for key in ("distance_p90", "hsr_p90", "sprint_p90", "accel_p90",
                    "decel_p90", "mech_load_p90"):
            M[key] = _null(key, why)

    # ---- spatial
    _spatial(M, person, tracks, world, ks, all_xy, scale90, obs_s)

    # ---- biomechanics
    _biomech(M, out, person, pose)

    out["bands"] = {k: schema.band(k, v["v"]) for k, v in M.items() if v.get("v") is not None}
    rejected = [k for k, v in M.items() if "rejected" in v]
    if rejected:
        out["rejected"] = {k: M[k]["rejected"] for k in rejected}
        out["notes"].append(
            f"{len(rejected)} value(s) were outside human limits and were withheld "
            f"({', '.join(rejected[:6])}). That is a calibration symptom, not a "
            f"player one: mark four pitch landmarks for this camera and re-run.")
    return out


def _dist_above(ks, threshold: float) -> float:
    total = 0.0
    for k in ks:
        step = np.hypot(*np.diff(k.xy, axis=0).T)
        mask = k.v[:-1] >= threshold
        total += float(step[mask].sum())
    return total


def _best_acceleration(ks, tune) -> dict | None:
    """The cleanest run-up from near rest to speed anywhere in the match."""
    best = None
    for k in ks:
        v = k.v
        low = np.where(v < 1.5)[0]
        for i in low:
            j = i
            while j + 1 < len(v) and v[j + 1] > v[j] - 0.4 and (j - i) / k.run.fs < 6.0:
                j += 1
            if (j - i) < int(0.8 * k.run.fs) or v[j] < 5.0:
                continue
            fit = kin.fit_sprint(k.run.t[i:j + 1], v[i:j + 1])
            if not fit or fit["r2"] < 0.9:
                continue
            if best is None or fit["v_max"] > best["v_max"]:
                best = fit
    return best


def _spatial(M: dict, person: dict, tracks: dict, world: dict, ks, all_xy,
             scale90: float, obs_s: float) -> None:
    mine = set(person["tracks"])
    team = person.get("team")
    nn, closing, gain = [], [], 0.0
    prev = None
    for t in sorted(world):
        here = world[t]
        me = next(((x, y) for tid, _, x, y in here if tid in mine), None)
        if me is None:
            prev = None
            continue
        others = [(x, y) for tid, tm, x, y in here
                  if tid not in mine and tm != team and tm != "?"]
        if not others:
            prev = None
            continue
        d = min(math.hypot(x - me[0], y - me[1]) for x, y in others)
        nn.append(d)
        if prev is not None:
            dt, pd = t - prev[0], prev[1]
            if 0 < dt < 0.5:
                rate = (d - pd) / dt
                if rate < 0:
                    closing.append(-rate)
                else:
                    gain += rate * dt
        prev = (t, d)

    if len(nn) >= 50:
        M["nn_dist_mean"] = schema.value("nn_dist_mean", float(np.mean(nn)))
        M["approach_speed_p95"] = schema.value(
            "approach_speed_p95", float(np.percentile(closing, 95)) if closing else 0.0)
        M["space_gain_p90"] = schema.value("space_gain_p90", gain * scale90)
    else:
        why = f"opponents were positioned in only {len(nn)} shared frames"
        for key in ("nn_dist_mean", "approach_speed_p95", "space_gain_p90"):
            M[key] = _null(key, why)
    area = kin.ellipse_area(all_xy)
    M["pitch_area"] = (schema.value("pitch_area", area) if np.isfinite(area)
                       else _null("pitch_area", "too few positions"))


def _biomech(M: dict, out: dict, person: dict, pose: dict) -> None:
    poses = pose.get("poses") or []
    mine = set(person["tracks"])
    subset = [p for p in poses if p.get("id") in mine]
    if len(subset) < 40:
        why = (f"{len(subset)} skeletons for this player; joint kinematics need at "
               "least 40 within the effort windows")
        for key in ("stride_freq", "stride_len", "contact_ratio", "trunk_lean_accel",
                    "trunk_lean_max", "knee_flex_swing", "knee_ext_vel", "hip_ext_vel",
                    "hip_rom", "knee_valgus_cod", "plant_shin_angle", "gait_asymmetry"):
            M[key] = _null(key, why)
        return

    sides = {}
    for side in ("l", "r"):
        t_h, hip = s04_pose.series(subset, next(iter(mine)), f"{side}_hip")
        sides[side] = {}
        for joint in ("hip", "knee", "ankle", "shoulder"):
            ts, pts = _side_series(subset, mine, f"{side}_{joint}")
            sides[side][joint] = (ts, pts)
        del t_h, hip

    knee_angles, hip_angles, knee_vels, hip_vels, roms = [], [], [], [], {}
    for side, joints in sides.items():
        common = _align(joints["hip"], joints["knee"], joints["ankle"])
        if common is None:
            continue
        ts, hip_p, knee_p, ankle_p = common
        ka = s04_pose.angle(hip_p, knee_p, ankle_p)
        ha = s04_pose.angle(knee_p, hip_p, np.stack(
            [hip_p[:, 0], hip_p[:, 1] - 100.0], axis=1))
        ok = np.isfinite(ka)
        if ok.sum() < 20:
            continue
        fs = _rate(ts)
        knee_angles.append(np.nanmax(ka))
        hip_angles.append(np.nanmax(ha))
        roms[side] = float(np.nanpercentile(ha, 95) - np.nanpercentile(ha, 5))
        if fs:
            knee_vels.append(float(np.nanpercentile(np.abs(kin.derivative(
                _fillna(ka), fs)), 98)))
            hip_vels.append(float(np.nanpercentile(np.abs(kin.derivative(
                _fillna(ha), fs)), 98)))

    if knee_angles:
        M["knee_flex_swing"] = schema.value("knee_flex_swing", float(np.nanmax(knee_angles)))
    if hip_angles:
        M["hip_rom"] = (schema.value("hip_rom", float(np.mean(list(roms.values()))))
                        if roms else _null("hip_rom", "hip angle unstable"))
    if knee_vels:
        M["knee_ext_vel"] = schema.value("knee_ext_vel", float(np.max(knee_vels)))
    if hip_vels:
        M["hip_ext_vel"] = schema.value("hip_ext_vel", float(np.max(hip_vels)))
    if len(roms) == 2:
        l, r = roms["l"], roms["r"]
        M["gait_asymmetry"] = schema.value("gait_asymmetry",
                                           100.0 * abs(l - r) / max(l, r, 1e-6))

    trunk = _trunk_lean(subset, mine)
    if trunk:
        M["trunk_lean_accel"] = schema.value("trunk_lean_accel", trunk["accel"])
        M["trunk_lean_max"] = schema.value("trunk_lean_max", trunk["upright"])

    stride = _stride(subset, mine)
    if stride:
        M["stride_freq"] = schema.value("stride_freq", stride["freq"],
                                        note=f"from {stride['n']} samples")
        vmax = M.get("v_max", {}).get("v")
        if vmax:
            M["stride_len"] = schema.value("stride_len", vmax / stride["freq"])
        M["contact_ratio"] = schema.value("contact_ratio", stride["contact_pct"])

    for key in ("knee_valgus_cod", "plant_shin_angle"):
        if key not in M:
            M[key] = _null(key, "frontal-plane joint angles need a second camera or "
                                "a known camera pose; this one has neither")
    for key in ("stride_freq", "stride_len", "contact_ratio", "trunk_lean_accel",
                "trunk_lean_max", "knee_flex_swing", "knee_ext_vel", "hip_ext_vel",
                "hip_rom", "gait_asymmetry"):
        M.setdefault(key, _null(key, "not recoverable from the skeletons available"))


def _side_series(poses: list[dict], ids: set, name: str):
    idx = s04_pose.KP[name]
    ts, pts = [], []
    for p in poses:
        if p.get("id") not in ids or p["sc"][idx] < 0.35:
            continue
        ts.append(p["t"])
        pts.append(p["kp"][idx])
    if not ts:
        return np.array([]), np.zeros((0, 2))
    order = np.argsort(ts)
    return np.array(ts)[order], np.array(pts, float)[order]


def _align(*series):
    """Intersect the timestamps of several keypoint series."""
    sets = [set(np.round(s[0], 3)) for s in series if len(s[0])]
    if len(sets) != len(series) or not sets:
        return None
    common = sorted(set.intersection(*sets))
    if len(common) < 20:
        return None
    out = [np.array(common)]
    for ts, pts in series:
        keyed = {round(t, 3): p for t, p in zip(ts, pts)}
        out.append(np.array([keyed[t] for t in common]))
    return tuple(out)


def _rate(ts: np.ndarray) -> float | None:
    if len(ts) < 5:
        return None
    dt = float(np.median(np.diff(ts)))
    return 1.0 / dt if dt > 1e-6 else None


def _fillna(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    idx = np.arange(len(x))
    x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def _trunk_lean(poses: list[dict], ids: set) -> dict | None:
    ts_s, sh = _side_series(poses, ids, "l_shoulder")
    ts_h, hp = _side_series(poses, ids, "l_hip")
    aligned = _align((ts_s, sh), (ts_h, hp))
    if aligned is None:
        return None
    _, shoulder, hip = aligned
    lean = s04_pose.from_vertical(hip, shoulder)
    lean = lean[np.isfinite(lean)]
    if len(lean) < 20:
        return None
    return {"accel": float(np.percentile(lean, 90)),
            "upright": float(np.percentile(lean, 25))}


def _stride(poses: list[dict], ids: set) -> dict | None:
    """Stride frequency from the ankle separation signal.

    The horizontal gap between the ankles oscillates once per stride, and its
    dominant frequency survives the noise on a broadcast skeleton far better
    than trying to detect individual foot strikes.
    """
    ts_l, la = _side_series(poses, ids, "l_ankle")
    ts_r, ra = _side_series(poses, ids, "r_ankle")
    aligned = _align((ts_l, la), (ts_r, ra))
    if aligned is None:
        return None
    ts, left, right = aligned
    fs = _rate(ts)
    if not fs or len(ts) < 32:
        return None
    sep = left[:, 0] - right[:, 0]
    sep = sep - sep.mean()
    spec = np.abs(np.fft.rfft(sep * np.hanning(len(sep))))
    freqs = np.fft.rfftfreq(len(sep), 1.0 / fs)
    band = (freqs > 1.5) & (freqs < 6.0)
    if not band.any():
        return None
    freq = float(freqs[band][np.argmax(spec[band])])
    vy = np.abs(kin.derivative(_fillna(left[:, 1]), fs))
    contact = float((vy < np.percentile(vy, 35)).mean() * 100.0)
    return {"freq": freq, "n": int(len(ts)), "contact_pct": contact}
