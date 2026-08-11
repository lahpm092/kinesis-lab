"""Stage 04 - skeletons, but only where the movement is worth measuring.

A 55-minute live-play cut holds roughly 22 players x 25 fps x 3300 s = 1.8
million player crops. Posing all of them would take days and answer a question
nobody asked: a player jogging back into shape tells you nothing about their
knee extension velocity.

So this stage first finds the efforts - sprints, hard accelerations, hard
braking, and turns - from the pitch-space tracks, then poses only those windows,
at full frame rate. That is typically one to two percent of the crops and it is
where every joint-angle metric in the catalogue actually lives.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import kinematics as kin
from .. import remote, store
from ..config import CFG, POSE_MODELS
from . import s03_calibrate

# Halpe-26, which is what RTMPose returns through rtmlib.
KP = {
    "nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4,
    "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
    "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16,
    "head": 17, "neck": 18, "hip": 19,
    "l_bigtoe": 20, "r_bigtoe": 21, "l_smalltoe": 22, "r_smalltoe": 23,
    "l_heel": 24, "r_heel": 25,
}


def effort_windows(mid: str, *, pad_s: float = 0.4,
                   max_windows: int | None = 400) -> list[dict]:
    """Which (track, t0, t1) windows deserve a skeleton, best efforts first."""
    seg = store.get_stage(mid, "segment")
    cal = store.get_stage(mid, "calibrate")
    if not seg or not cal:
        raise RuntimeError("segment and calibrate must run before pose")
    proj = s03_calibrate.Projector(cal)
    if not proj.ok:
        raise RuntimeError(f"calibration unusable: {cal.get('error') or cal.get('note')}")

    tune = CFG.tuning
    fs = seg["fps"]
    out: list[dict] = []
    for tr in seg["tracks"]:
        boxes = np.array(tr["box"], float)
        feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
        pitch = proj.to_pitch(feet)
        for run in kin.runs_from_track(tr["t"], pitch, tr.get("seg", []), fs=fs):
            k = kin.kinematics(run, cutoff=tune.smooth_hz)
            found = kin.efforts(k, sprint_min=tune.sprint_min_speed,
                                accel_min=tune.accel_min, decel_min=tune.decel_min)
            found += kin.cod_events(k, min_angle_deg=tune.cod_min_angle,
                                    min_entry_v=tune.cod_min_entry)
            for e in found:
                out.append({
                    "track": tr["id"], "kind": e.kind,
                    "t0": round(max(run.t[0], e.t0 - pad_s), 3),
                    "t1": round(min(run.t[-1], e.t1 + pad_s), 3),
                    "peak": round(e.peak, 3),
                    "rank": abs(e.peak),
                })
    # Keep the best of each kind rather than the globally largest numbers, so a
    # player with one enormous sprint does not crowd out every turn in the match.
    out.sort(key=lambda w: -w["rank"])
    if max_windows:
        per_kind: dict[str, int] = {}
        quota = max(1, max_windows // 4)
        kept = []
        for w in out:
            n = per_kind.get(w["kind"], 0)
            if n >= quota:
                continue
            per_kind[w["kind"]] = n + 1
            kept.append(w)
            if len(kept) >= max_windows:
                break
        out = kept
    out.sort(key=lambda w: (w["t0"], w["track"]))
    return out


def _boxes_for(seg: dict, windows: list[dict], fps: float) -> list[dict]:
    """Interpolate each track's box onto the pose frame rate inside its window."""
    by_id = {tr["id"]: tr for tr in seg["tracks"]}
    req: list[dict] = []
    for w in windows:
        tr = by_id.get(w["track"])
        if tr is None:
            continue
        t = np.array(tr["t"], float)
        b = np.array(tr["box"], float)
        grid = np.arange(w["t0"], w["t1"] + 1e-9, 1.0 / fps)
        grid = grid[(grid >= t[0]) & (grid <= t[-1])]
        for tt in grid:
            box = [float(np.interp(tt, t, b[:, c])) for c in range(4)]
            if box[3] - box[1] < CFG.tuning.min_box_h:
                continue
            req.append({"t": round(float(tt), 3), "box": [round(v, 1) for v in box],
                        "id": tr["id"]})
    return req


def run(mid: str, *, max_windows: int | None = 400, on_progress=None) -> dict:
    seg = store.get_stage(mid, "segment")
    rel = store.get_stage(mid, "relevance")
    if not seg or not rel:
        raise RuntimeError("relevance and segment must run before pose")
    play = Path(rel["play_video"])
    fps = CFG.tuning.pose_fps
    windows = effort_windows(mid, max_windows=max_windows)
    requests = _boxes_for(seg, windows, fps)

    poses: list[dict] = []
    backend = "none"
    if requests:
        if remote.worker_alive():
            backend = "remote"
            with remote.Session(warm="pose", model=CFG.models.pose):
                rv = remote.push_file(play, name=f"{mid}_play{play.suffix}")
                chunk = 4000
                for i in range(0, len(requests), chunk):
                    part = requests[i:i + chunk]
                    res = remote.job("pose", {
                        "video": rv, "fps": fps, "width": seg["width"],
                        "boxes": part, "model": CFG.models.pose,
                        "start": part[0]["t"], "end": part[-1]["t"] + 1.0 / fps,
                    }, timeout=3600)
                    poses.extend(res.get("poses", []))
                    if on_progress:
                        on_progress(min(i + chunk, len(requests)), len(requests))
        else:
            backend = "local"
            poses = _pose_local(play, requests, fps=fps, width=seg["width"],
                                on_progress=on_progress)

    payload = {
        "match_id": mid, "backend": backend, "model": CFG.models.pose,
        "fps": fps, "keypoints": "halpe26",
        "n_windows": len(windows), "n_requested": len(requests), "n_poses": len(poses),
        "windows": windows,
        "poses": poses,
    }
    store.put_stage(mid, "pose", payload)
    return payload


def _pose_local(play: Path, requests: list[dict], *, fps: float, width: int,
                on_progress=None) -> list[dict]:
    """rtmlib on whatever accelerator this machine has. Slow but real."""
    try:
        from rtmlib import RTMPose
    except ImportError as exc:
        raise RuntimeError(
            "no GPU worker and rtmlib is not installed locally; "
            "start `klab gpu serve` or pip install rtmlib onnxruntime"
        ) from exc
    from .. import media

    spec = POSE_MODELS[CFG.models.pose]
    est = RTMPose(onnx_model=spec["url"], model_input_size=spec["input"],
                  backend="onnxruntime", device="cpu")
    by_frame: dict[int, list[dict]] = {}
    for r in requests:
        by_frame.setdefault(int(round(r["t"] * fps)), []).append(r)
    t0 = min(r["t"] for r in requests)
    t1 = max(r["t"] for r in requests)
    out: list[dict] = []
    done = 0
    for t, frame in media.frames(play, fps=fps, width=width, start=t0, end=t1 + 1.0):
        idx = int(round(t * fps))
        group = by_frame.get(idx)
        if not group:
            continue
        bgr = frame[:, :, ::-1]
        bboxes = np.array([g["box"] for g in group], dtype=np.float32)
        kpts, scores = est(bgr, bboxes=bboxes)
        for k, g in enumerate(group):
            out.append({"t": round(t, 3), "id": g["id"],
                        "kp": [[round(float(x), 1), round(float(y), 1)] for x, y in kpts[k]],
                        "sc": [round(float(s), 3) for s in scores[k]]})
        done += len(group)
        if on_progress:
            on_progress(done, len(requests))
    return out


# ---------------------------------------------------------------- joint angles

def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle at b, in degrees, for stacks of 2D points."""
    ba = a - b
    bc = c - b
    num = (ba * bc).sum(axis=-1)
    den = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    den = np.where(den < 1e-9, np.nan, den)
    return np.degrees(np.arccos(np.clip(num / den, -1.0, 1.0)))


def from_vertical(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle of the a->b axis away from image vertical, in degrees.

    Positive is a lean in either direction; the sign is not meaningful in one
    camera without knowing which way the player faces, so magnitude is what the
    catalogue publishes.
    """
    d = b - a
    return np.degrees(np.arctan2(np.abs(d[..., 0]), np.abs(d[..., 1]) + 1e-9))


def series(poses: list[dict], track_id: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(times, Nx2) for one keypoint of one track, confidence-gated."""
    idx = KP[name]
    ts, pts = [], []
    for p in poses:
        if p.get("id") != track_id:
            continue
        if p["sc"][idx] < 0.35:
            continue
        ts.append(p["t"])
        pts.append(p["kp"][idx])
    if not ts:
        return np.array([]), np.zeros((0, 2))
    order = np.argsort(ts)
    return np.array(ts)[order], np.array(pts, float)[order]
