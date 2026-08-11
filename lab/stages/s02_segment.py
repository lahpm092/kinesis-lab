"""Stage 02 - find the players and the ball, and hold their identity in time.

Runs on the live-play cut from stage 01, never on the source. Two tiers:

  sam     SAM 3.1 on the GPU box. Concept prompts ("soccer player", "soccer
          ball") return every instance at once with per-pixel masks and joint
          multi-object tracking, which is what the Multiplex checkpoint added.
  detect  Torchvision detector plus the IoU/velocity tracker. Runs anywhere,
          including this laptop. Boxes, no masks.

Both write the same artifact, distinguished by `has_mask`. Track ids are only
ever continuous inside one kept segment: the tracker retires everything at a
splice, because a cut is not motion.
"""
from __future__ import annotations

import time
from pathlib import Path

from .. import detect, media, remote, store
from ..config import CFG, WORK

CONCEPTS = ["soccer player", "soccer ball"]


def _segment_index(rel: dict, play_t: float) -> int:
    for i, seg in enumerate(rel["segments"]):
        if seg["play_t0"] <= play_t <= seg["play_t1"] + 1e-6:
            return i
    return max(0, len(rel["segments"]) - 1)


def run(mid: str, *, tier: str | None = None, limit_s: float | None = None,
        width: int = 960, on_progress=None) -> dict:
    rel = store.get_stage(mid, "relevance")
    if not rel or not rel.get("play_video"):
        raise RuntimeError(f"match {mid} has no live-play cut; run relevance first")
    play = Path(rel["play_video"])
    if not play.exists():
        raise FileNotFoundError(f"{play} is gone; re-run relevance")

    tier = tier or ("sam" if remote.worker_alive() else "detect")
    fps = CFG.tuning.seg_fps
    duration = min(rel["kept_s"], limit_s) if limit_s else rel["kept_s"]
    t0 = time.time()

    if tier == "sam":
        payload = _run_sam(mid, play, rel, fps=fps, width=width, duration=duration,
                           on_progress=on_progress)
    else:
        payload = _run_detect(mid, play, rel, fps=fps, width=width, duration=duration,
                              on_progress=on_progress)

    payload.update({
        "match_id": mid, "tier": tier, "fps": fps, "width": width,
        "source": str(play), "processed_s": round(duration, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "rate_x_realtime": round(duration / max(1e-6, time.time() - t0), 2),
    })
    store.put_stage(mid, "segment", payload)
    return payload


def _finish(tracker: detect.Tracker, width: int, height: int, has_mask: bool) -> dict:
    tracks = tracker.finish()
    players = [t for t in tracks if t.cls == "player"]
    balls = [t for t in tracks if t.cls == "ball"]
    return {
        "has_mask": has_mask,
        "frame_size": [width, height],
        "n_tracks": len(players),
        "n_ball_tracks": len(balls),
        "tracks": [t.as_dict() for t in players],
        "ball": [t.as_dict() for t in balls],
    }


def _run_detect(mid: str, play: Path, rel: dict, *, fps: float, width: int,
                duration: float, on_progress=None) -> dict:
    """Local (or any-torchvision) tier. Streams frames, batches the detector."""
    tracker = detect.Tracker()
    buf: list = []
    times: list[float] = []
    n = 0
    height = 0
    expected = max(1, int(duration * fps))

    def flush():
        nonlocal buf, times
        if not buf:
            return
        for t, dets in zip(times, detect.detect_local(buf)):
            tracker.update(t, dets, seg=_segment_index(rel, t))
        buf, times = [], []

    for t, frame in media.frames(play, fps=fps, width=width, end=duration):
        height = frame.shape[0]
        buf.append(frame)
        times.append(t)
        n += 1
        if len(buf) >= 8:
            flush()
            if on_progress:
                on_progress(n, expected)
    flush()
    if on_progress:
        on_progress(expected, expected)
    return _finish(tracker, width, height, has_mask=False)


def _run_sam(mid: str, play: Path, rel: dict, *, fps: float, width: int,
             duration: float, chunk_s: float = 60.0, overlap_s: float = 1.0,
             on_progress=None) -> dict:
    """SAM 3.1 tier, chunked.

    SAM's video state holds every frame it is propagating, so a 55-minute cut
    cannot go in as one call - it would want tens of gigabytes of frame buffer
    before a single weight is loaded. Chunks of a minute with a second of
    overlap keep the state small; ids are re-stitched across the seam by IoU on
    the overlapping frames, which is reliable because the same instance is
    genuinely present in both.
    """
    with remote.Session():
        remote_video = remote.push_file(play, name=f"{mid}_play{play.suffix}")
        tracker = detect.Tracker(iou_gate=0.4)
        height = 0
        start = 0.0
        while start < duration:
            end = min(duration, start + chunk_s)
            res = remote.job("sam_track", {
                "video": remote_video, "prompts": CONCEPTS,
                "fps": fps, "width": width,
                "start": max(0.0, start - (overlap_s if start else 0.0)), "end": end,
            }, timeout=3600)
            for fr in res.get("frames", []):
                t = float(fr["t"])
                if t < start - 1e-6:
                    continue  # overlap region: already tracked in the last chunk
                dets = []
                for d in fr.get("dets", []):
                    box = tuple(float(v) for v in d["box"])
                    cls = "ball" if d.get("concept", "").endswith("ball") else "player"
                    if cls == "player" and (box[3] - box[1]) < CFG.tuning.min_box_h:
                        continue
                    dets.append((box, float(d.get("score", 1.0)), cls))
                tracker.update(t, dets, seg=_segment_index(rel, t))
                height = height or int(res.get("height") or 0)
            start = end
            if on_progress:
                on_progress(int(start), int(duration))
    return _finish(tracker, width, height, has_mask=True)
