"""Stage 00 - register a match video.

Nothing is decoded beyond a probe and one poster frame. A two-hour file is
registered in well under a second, which is the point: the operator adds a
folder of matches and the pipeline decides later what is worth decoding.
"""
from __future__ import annotations

from pathlib import Path

from .. import media, store
from ..config import MEDIA


def run(video: Path, *, name: str | None = None) -> dict:
    video = video.expanduser().resolve()
    if not video.exists():
        raise FileNotFoundError(video)
    if not media.have_ffmpeg():
        raise RuntimeError("ffmpeg is not on PATH; klab needs it for every stage")

    p = media.probe(video)
    mid = store.match_id(video)

    poster = MEDIA / "posters" / f"{mid}.jpg"
    poster_rel = None
    try:
        media.still(video, min(60.0, p.duration_s * 0.25), poster, width=640)
        poster_rel = f"posters/{mid}.jpg"
    except media.MediaError:
        pass

    payload = {
        "match_id": mid,
        "name": name or video.stem,
        "path": str(video),
        "duration_s": round(p.duration_s, 3),
        "width": p.width,
        "height": p.height,
        "fps": round(p.fps, 4),
        "codec": p.codec,
        "size_bytes": p.size_bytes,
        "has_audio": p.has_audio,
        "poster": poster_rel,
        "warnings": _warnings(p),
    }
    store.put_stage(mid, "ingest", payload)
    return payload


def _warnings(p: media.Probe) -> list[str]:
    out = []
    if p.fps and p.fps < 24:
        out.append(f"{p.fps:.1f} fps: below 24 fps, contact time and peak joint "
                   "velocities will be under-resolved")
    if p.height < 700:
        out.append(f"{p.width}x{p.height}: distant players will be under 48 px tall, "
                   "so their skeletons will be dropped")
    if p.duration_s < 300:
        out.append("under 5 minutes of footage: per-90 rates will carry wide intervals")
    return out


def add_many(paths: list[Path]) -> list[dict]:
    out = []
    for path in paths:
        for video in media.find_videos(path):
            out.append(run(video))
    return out
