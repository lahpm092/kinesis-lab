"""Stage 01 - the first filter: keep only live play.

A broadcast of a two-hour match contains maybe 55 minutes of ball-in-play. The
rest is stoppages, replays, crowd shots, studio, graphics and the half-time
break. Everything downstream is expensive per second, so this stage runs first
and hands the rest of the pipeline a much shorter file.

Two reasons this is not just a cost saving:

  * Replays are usually slow motion and often from a second camera. Measuring
    speed on them would be wrong, not merely wasteful, and the same action would
    be counted twice.
  * Cuts break motion continuity. Downstream stages must never differentiate
    position across a splice, so the kept segments are published with their
    source times and every consumer is expected to respect the boundaries.

How the decision is made: the window is reduced to a contact sheet of a few
frames and a video-language model labels it. A cheap local prefilter answers the
easy half - a window with essentially no pitch in it is not live play - and only
the rest costs a model call.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import media, remote, store
from ..config import CFG, WORK

LABELS = ["live_play", "stoppage", "replay", "studio", "crowd", "graphic", "warmup"]
KEEP = {"live_play"}

PROMPT = """You are filtering broadcast football footage for a biomechanics lab.
The image is a contact sheet: frames sampled in time order, left to right, top to bottom, from one short window of a match broadcast.

Label the window with exactly one of:
  live_play - the match is being played, from a normal broadcast camera, at normal speed. The ball is in play.
  stoppage  - players on the pitch but the ball is dead: free kick being set, throw-in, injury, substitution, celebration, walking, arguing with the referee.
  replay    - a repeat of an action just shown, usually slow motion, a tighter angle, or entering behind a wipe or a logo transition.
  studio    - presenters, pundits, an indoor set, or a commentator on camera.
  crowd     - spectators, a manager, the bench, or a close-up of one face filling the frame.
  graphic   - a scoreboard, a lineup, an advert, a statistics overlay filling the frame, or a black frame.
  warmup    - players on the pitch before kickoff or at half time, not playing a match.

Rules:
  If any frame in the window is slow motion or a tight action close-up that repeats an earlier moment, answer replay.
  A wide or medium camera following the ball, with players running, is live_play even if the ball is not visible in every frame.
  A tight close-up of a single player standing still is not live_play.

Reply with JSON only: {"label": "<one label>", "confidence": <0.0-1.0>, "why": "<at most 12 words>"}"""


def _pitch_fraction(frame: np.ndarray) -> float:
    """Share of the frame that looks like grass.

    Chromaticity, not brightness: g / (r + g + b) against the 1/3 a neutral
    surface gives. Grass under evening floodlights on a worn pitch can be very
    dark and barely green - a night panorama in the test set reads a mean RGB of
    37, 40, 36, where any absolute "green is 12 above red" test finds nothing at
    all - but its green bias survives, because dividing out the brightness is
    exactly what makes it survive.

    Crude on purpose. It answers "is there a pitch here", which is enough to
    skip studio, graphics and crowd close-ups without paying for a model call.
    Anything above the floor goes to the model, and the floors themselves are
    relative to the match's own distribution.
    """
    f = frame[::4, ::4].astype(np.float32)
    total = f.sum(axis=-1) + 1.0
    return float((f[..., 1] / total > 0.355).mean())


def _windows(duration: float, window_s: float) -> list[tuple[float, float]]:
    out, t = [], 0.0
    while t < duration:
        out.append((t, min(duration, t + window_s)))
        t += window_s
    return out


def _sheet_times(a: float, b: float, n: int) -> list[float]:
    if n <= 1:
        return [(a + b) / 2]
    step = (b - a) / n
    return [a + step * (i + 0.5) for i in range(n)]


def _merge(kept: list[tuple[float, float]], *, pad: float, bridge: float,
           min_len: float, duration: float) -> list[tuple[float, float]]:
    if not kept:
        return []
    padded = [(max(0.0, a - pad), min(duration, b + pad)) for a, b in sorted(kept)]
    merged = [list(padded[0])]
    for a, b in padded[1:]:
        if a - merged[-1][1] <= bridge:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_len]


def pitch_floors(pitch: dict[int, float]) -> tuple[float, float]:
    """Thresholds relative to this match's own pitch-fraction distribution.

    An absolute green threshold does not survive contact with real footage: a
    letterboxed panorama, an evening kickoff under floodlights and a worn late-
    season pitch all read very differently. So the reference is the 90th
    percentile of the match itself - whatever "clearly looking at the pitch"
    looks like in this broadcast - and the floors are fractions of it.

    Returns (drop_floor, keep_floor). The first is the cheap drop before a model
    call; the second is the much less confident cut used when no model exists.
    """
    vals = sorted(pitch.values())
    if not vals:
        return 0.05, 0.25
    p90 = vals[int(0.9 * (len(vals) - 1))]
    return max(0.02, 0.15 * p90), max(0.05, 0.45 * p90)


def _decide_with_model(src: Path, wins, pitch, workdir: Path, tiles_per_window: int,
                       on_progress) -> tuple[list[dict], int]:
    decisions: list[dict] = []
    prefiltered = 0
    drop_floor, _ = pitch_floors(pitch)
    # Warm up first: the model must be resident before the first window, not
    # downloaded inside it.
    with remote.Session(warm="vlm", model=CFG.models.vlm):
        for i, (a, b) in enumerate(wins):
            frac = pitch.get(i, 0.0)
            if frac < drop_floor:
                decisions.append({"i": i, "t0": round(a, 2), "t1": round(b, 2),
                                  "label": "graphic", "confidence": 0.5,
                                  "why": "no pitch in frame", "by": "prefilter",
                                  "pitch_fraction": round(frac, 4)})
                prefiltered += 1
            else:
                sheet = workdir / f"w{i:06d}.jpg"
                try:
                    media.contact_sheet(src, _sheet_times(a, b, tiles_per_window), sheet,
                                        cols=min(4, tiles_per_window), tile_w=320)
                    res = remote.job("vlm_classify", {
                        "image_b64": remote.encode_image(sheet),
                        "prompt": PROMPT,
                        "labels": LABELS,
                        "max_new_tokens": 96,
                    }, timeout=180)
                    label = res.get("label") or "stoppage"
                    decisions.append({"i": i, "t0": round(a, 2), "t1": round(b, 2),
                                      "label": label if label in LABELS else "stoppage",
                                      "confidence": float(res.get("confidence") or 0.0),
                                      "why": (res.get("why") or "")[:80], "by": "vlm",
                                      "pitch_fraction": round(frac, 4)})
                finally:
                    sheet.unlink(missing_ok=True)
            if on_progress:
                on_progress(i + 1, len(wins))
    return decisions, prefiltered


def _decide_without_model(wins, pitch, on_progress) -> tuple[list[dict], int]:
    """Prefilter only. Blunt: it separates pitch from not-pitch, and nothing
    else, so replays and stoppages survive into the cut. The threshold is
    raised because there is no second opinion behind it."""
    decisions: list[dict] = []
    dropped = 0
    _, keep_floor = pitch_floors(pitch)
    for i, (a, b) in enumerate(wins):
        frac = pitch.get(i, 0.0)
        live = frac >= keep_floor
        decisions.append({"i": i, "t0": round(a, 2), "t1": round(b, 2),
                          "label": "live_play" if live else "graphic",
                          "confidence": 0.3, "by": "prefilter",
                          "why": f"pitch fraction {frac:.2f} against a floor of {keep_floor:.2f}",
                          "pitch_fraction": round(frac, 4)})
        if not live:
            dropped += 1
        if on_progress:
            on_progress(i + 1, len(wins))
    return decisions, dropped


def run(mid: str, *, limit_s: float | None = None, require_vlm: bool | None = None,
        on_progress=None) -> dict:
    """`require_vlm` defaults to "use it if it is there".

    With no video model reachable the stage still runs, on the prefilter alone.
    That is a much blunter instrument - it can tell a studio shot from a pitch
    and nothing else, so replays and stoppages survive into the cut - and the
    artifact says so in `filter` and in every consumer's provenance. Set
    require_vlm=True to make its absence an error instead.
    """
    ing = store.get_stage(mid, "ingest")
    if not ing:
        raise RuntimeError(f"match {mid} has not been ingested")
    src = Path(ing["path"])
    tune = CFG.tuning
    duration = float(ing["duration_s"])
    if limit_s:
        duration = min(duration, limit_s)

    has_vlm = remote.worker_alive() is not None
    if require_vlm and not has_vlm:
        raise remote.RemoteUnavailable(
            "the relevance filter wants the video model; start `klab gpu serve`")

    wins = _windows(duration, tune.window_s)
    tiles_per_window = max(1, int(round(tune.window_s * tune.scan_fps)))
    workdir = WORK / mid / "relevance"
    workdir.mkdir(parents=True, exist_ok=True)

    # One decode pass at the scan rate gives every tile timestamp we need for
    # the prefilter. Cheap: a 2 h match at 0.5 fps and 320 px is a few thousand
    # small frames.
    pitch: dict[int, float] = {}
    for t, frame in media.frames(src, fps=tune.scan_fps, width=320, end=duration):
        idx = min(len(wins) - 1, int(t // tune.window_s))
        pitch[idx] = max(pitch.get(idx, 0.0), _pitch_fraction(frame))

    if has_vlm:
        decisions, prefiltered = _decide_with_model(
            src, wins, pitch, workdir, tiles_per_window, on_progress)
    else:
        decisions, prefiltered = _decide_without_model(wins, pitch, on_progress)

    kept_raw = [(d["t0"], d["t1"]) for d in decisions if d["label"] in KEEP]
    segments = _merge(kept_raw, pad=tune.keep_pad_s, bridge=tune.bridge_gap_s,
                      min_len=tune.min_segment_s, duration=duration)

    play = WORK / mid / "play.mp4"
    if segments:
        media.cut_concat(src, segments, play)
    kept_s = sum(b - a for a, b in segments)

    # The map from a time in play.mp4 back to a time in the source. Downstream
    # stages need it to keep motion continuous across the splices.
    offsets, acc = [], 0.0
    for a, b in segments:
        offsets.append({"play_t0": round(acc, 3), "play_t1": round(acc + (b - a), 3),
                        "src_t0": round(a, 3), "src_t1": round(b, 3)})
        acc += b - a

    counts = {label: sum(1 for d in decisions if d["label"] == label) for label in LABELS}
    payload = {
        "match_id": mid,
        "filter": "vlm" if has_vlm else "prefilter-only",
        "filter_note": ("" if has_vlm else
                        "no video model was reachable, so this cut is pitch-visible "
                        "footage rather than live play: replays and stoppages are "
                        "still in it, and replays are usually slow motion, so any "
                        "speed measured downstream of this run is suspect"),
        "model": CFG.models.vlm if has_vlm else None,
        "window_s": tune.window_s,
        "scan_fps": tune.scan_fps,
        "scanned_s": round(duration, 2),
        "windows": len(wins),
        "prefiltered_windows": prefiltered,
        "vlm_windows": len(wins) - prefiltered,
        "label_counts": counts,
        "kept_s": round(kept_s, 2),
        "kept_fraction": round(kept_s / duration, 4) if duration else 0.0,
        "segments": offsets,
        "play_video": str(play) if segments else None,
        "decisions": decisions,
    }
    store.put_stage(mid, "relevance", payload)
    return payload


def source_time(mid: str, play_t: float) -> float | None:
    """Map a timestamp in play.mp4 back to the source video."""
    rel = store.get_stage(mid, "relevance")
    if not rel:
        return None
    for seg in rel["segments"]:
        if seg["play_t0"] <= play_t <= seg["play_t1"]:
            return seg["src_t0"] + (play_t - seg["play_t0"])
    return None


def segment_of(mid: str, play_t: float) -> int | None:
    """Which kept segment a play-time falls in. Consumers must not compute a
    derivative across two different segment indices."""
    rel = store.get_stage(mid, "relevance")
    if not rel:
        return None
    for i, seg in enumerate(rel["segments"]):
        if seg["play_t0"] <= play_t <= seg["play_t1"]:
            return i
    return None
