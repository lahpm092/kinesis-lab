"""On-disk artifact store. JSON per match stage, JSON per player.

Every stage writes exactly one artifact and reads only artifacts. That makes
each stage restartable, and makes the pipeline inspectable with `cat`.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from .config import MATCHES, MEDIA, PLAYERS, STORE

STAGES = [
    "ingest",
    "relevance",
    "segment",
    "calibrate",
    "pose",
    "identify",
    "metrics",
]


def write_json(path: Path, payload: Any) -> Path:
    """Atomic write, so a killed job never leaves half an artifact behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(payload, fh, indent=1, default=_fallback)
        os.replace(tmp, path)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _fallback(o: Any):
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return default


# --------------------------------------------------------------------- match

def match_id(video: Path) -> str:
    """Stable id from the file's identity, not its name: size plus a hash of
    the head and tail. Reading 2 MB of a two-hour file is instant."""
    h = hashlib.sha256()
    size = video.stat().st_size
    h.update(str(size).encode())
    with video.open("rb") as fh:
        h.update(fh.read(1 << 20))
        if size > (2 << 20):
            fh.seek(-(1 << 20), os.SEEK_END)
            h.update(fh.read(1 << 20))
    return h.hexdigest()[:12]


def match_dir(mid: str) -> Path:
    d = MATCHES / mid
    d.mkdir(parents=True, exist_ok=True)
    return d


def stage_path(mid: str, stage: str) -> Path:
    return match_dir(mid) / f"{stage}.json"


def put_stage(mid: str, stage: str, payload: dict) -> Path:
    payload = dict(payload)
    payload.setdefault("stage", stage)
    payload["written_at"] = time.time()
    return write_json(stage_path(mid, stage), payload)


def get_stage(mid: str, stage: str) -> dict | None:
    return read_json(stage_path(mid, stage))


def stage_status(mid: str) -> dict[str, bool]:
    return {s: stage_path(mid, s).exists() for s in STAGES}


def list_matches() -> list[dict]:
    out = []
    for d in sorted(MATCHES.iterdir()):
        if not d.is_dir():
            continue
        ing = read_json(d / "ingest.json")
        if not ing:
            continue
        out.append({
            "id": d.name,
            "name": ing.get("name"),
            "path": ing.get("path"),
            "duration_s": ing.get("duration_s"),
            "width": ing.get("width"),
            "height": ing.get("height"),
            "fps": ing.get("fps"),
            "size_bytes": ing.get("size_bytes"),
            "poster": ing.get("poster"),
            "added_at": ing.get("written_at"),
            "stages": stage_status(d.name),
        })
    out.sort(key=lambda m: m.get("added_at") or 0, reverse=True)
    return out


def drop_match(mid: str) -> bool:
    d = MATCHES / mid
    if not d.exists():
        return False
    for f in sorted(d.rglob("*"), reverse=True):
        f.unlink() if f.is_file() else f.rmdir()
    d.rmdir()
    return True


# -------------------------------------------------------------------- player

def player_path(pid: str) -> Path:
    return PLAYERS / f"{pid}.json"


def put_player(pid: str, payload: dict) -> Path:
    payload = dict(payload)
    payload["id"] = pid
    payload["written_at"] = time.time()
    return write_json(player_path(pid), payload)


def get_player(pid: str) -> dict | None:
    return read_json(player_path(pid))


def list_players() -> list[dict]:
    out = [read_json(p) for p in sorted(PLAYERS.glob("*.json"))]
    return [p for p in out if p]


def media_path(name: str) -> Path:
    p = MEDIA / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ settings

def settings() -> dict:
    return read_json(STORE / "settings.json", {}) or {}


def put_settings(payload: dict) -> Path:
    return write_json(STORE / "settings.json", payload)
