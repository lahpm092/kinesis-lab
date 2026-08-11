"""ffmpeg / ffprobe. Everything here is streaming: a two-hour 1080p file is
never decoded whole, and never copied unless we are cutting it.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .config import CFG

VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".m4v", ".avi", ".ts", ".mts", ".webm", ".mpg", ".mpeg"}


class MediaError(RuntimeError):
    pass


def have_ffmpeg() -> bool:
    return bool(shutil.which(CFG.ffmpeg) or Path(CFG.ffmpeg).exists())


@dataclass
class Probe:
    path: Path
    duration_s: float
    width: int
    height: int
    fps: float
    codec: str
    size_bytes: int
    has_audio: bool

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["path"] = str(self.path)
        return d


def probe(path: Path) -> Probe:
    argv = [CFG.ffprobe, "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(path)]
    res = subprocess.run(argv, capture_output=True, text=True)
    if res.returncode != 0:
        raise MediaError(f"ffprobe failed on {path.name}: {res.stderr.strip()[:400]}")
    info = json.loads(res.stdout)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise MediaError(f"{path.name} has no video stream")
    fps = _parse_rate(video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/0")
    duration = _duration(info, video, path, fps)
    return Probe(
        path=path,
        duration_s=duration,
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        fps=fps,
        codec=video.get("codec_name", "?"),
        size_bytes=path.stat().st_size,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


def _duration(info: dict, video: dict, path: Path, fps: float) -> float:
    """Length in seconds, falling back until something answers.

    A Matroska file that was truncated mid-download - or any stream written
    without a duration in the container - reports nothing in `format`. Counting
    packets always works and costs one read of the index, which is worth paying
    once at registration rather than discovering a zero-length match later.
    """
    for candidate in (info.get("format", {}).get("duration"), video.get("duration")):
        try:
            d = float(candidate)
            if d > 0:
                return d
        except (TypeError, ValueError):
            pass
    try:
        n = float(video.get("nb_frames") or 0)
        if n > 0 and fps > 0:
            return n / fps
    except (TypeError, ValueError):
        pass
    argv = [CFG.ffprobe, "-v", "error", "-count_packets", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)]
    res = subprocess.run(argv, capture_output=True, text=True)
    try:
        n = float(res.stdout.strip().split(",")[0])
        return n / fps if fps > 0 else 0.0
    except (TypeError, ValueError, IndexError):
        return 0.0


def _parse_rate(rate: str) -> float:
    try:
        num, _, den = rate.partition("/")
        den_f = float(den) if den else 1.0
        return float(num) / den_f if den_f else 0.0
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def frames(path: Path, *, fps: float, width: int = 640, start: float = 0.0,
           end: float | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Decode to RGB at a sample rate, yielding (timestamp_s, HxWx3 uint8).

    Piped raw so nothing hits disk. Height follows the source aspect.
    """
    p = probe(path)
    height = max(2, int(round(width * p.height / max(1, p.width))) // 2 * 2)
    argv = [CFG.ffmpeg, "-nostdin", "-v", "error"]
    if start:
        argv += ["-ss", f"{start:.3f}"]
    argv += ["-i", str(path)]
    if end is not None:
        argv += ["-t", f"{max(0.0, end - start):.3f}"]
    argv += ["-vf", f"fps={fps},scale={width}:{height}",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    nbytes = width * height * 3
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=nbytes * 4)
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(nbytes)
            if not buf or len(buf) < nbytes:
                break
            yield start + idx / fps, np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            idx += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait(timeout=10)


def still(path: Path, t: float, dest: Path, width: int = 960, quality: int = 4) -> Path:
    """One JPEG frame at time t."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    argv = [CFG.ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(path),
            "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", str(quality), str(dest)]
    res = subprocess.run(argv, capture_output=True, text=True)
    if res.returncode != 0:
        raise MediaError(f"still at {t:.1f}s failed: {res.stderr.strip()[:300]}")
    return dest


def crop(path: Path, t: float, box: tuple[int, int, int, int], dest: Path,
         out_w: int = 192) -> Path:
    """One JPEG crop (x, y, w, h in source pixels) at time t."""
    x, y, w, h = (max(0, int(v)) for v in box)
    dest.parent.mkdir(parents=True, exist_ok=True)
    argv = [CFG.ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(path),
            "-frames:v", "1", "-vf", f"crop={w}:{h}:{x}:{y},scale={out_w}:-2",
            "-q:v", "3", str(dest)]
    res = subprocess.run(argv, capture_output=True, text=True)
    if res.returncode != 0:
        raise MediaError(f"crop failed: {res.stderr.strip()[:300]}")
    return dest


def crop_rgb(path: Path, t: float, box: tuple[int, int, int, int],
             out_w: int = 24, out_h: int = 24) -> np.ndarray | None:
    """One crop at time t straight into a numpy array, no file in between."""
    x, y, w, h = (max(0, int(v)) for v in box)
    if w < 2 or h < 2:
        return None
    argv = [CFG.ffmpeg, "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path),
            "-frames:v", "1", "-vf", f"crop={w}:{h}:{x}:{y},scale={out_w}:{out_h}",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    res = subprocess.run(argv, capture_output=True)
    n = out_w * out_h * 3
    if res.returncode != 0 or len(res.stdout) < n:
        return None
    return np.frombuffer(res.stdout[:n], np.uint8).reshape(out_h, out_w, 3)


def cut_concat(path: Path, segments: list[tuple[float, float]], dest: Path,
               *, reencode: bool = False) -> Path:
    """Join the kept segments into one file.

    Stream copy by default - a two-hour match reduces to its live play in about
    the time it takes to read the file once. Copy cuts land on keyframes, which
    moves a boundary by up to a GOP; the kept segments are padded for exactly
    that reason. Pass reencode=True when frame-exact boundaries matter more
    than speed.
    """
    if not segments:
        raise MediaError("nothing to cut: no segments were kept")
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    tmpdir = dest.parent / f".{dest.stem}_parts"
    tmpdir.mkdir(exist_ok=True)
    try:
        for i, (a, b) in enumerate(segments):
            part = tmpdir / f"{i:05d}{dest.suffix}"
            argv = [CFG.ffmpeg, "-nostdin", "-v", "error", "-y",
                    "-ss", f"{a:.3f}", "-i", str(path), "-t", f"{max(0.0, b - a):.3f}"]
            argv += (["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-an"]
                     if reencode else ["-c", "copy", "-an"])
            argv += [str(part)]
            res = subprocess.run(argv, capture_output=True, text=True)
            if res.returncode != 0 or not part.exists():
                raise MediaError(f"cut {a:.1f}-{b:.1f}s failed: {res.stderr.strip()[:300]}")
            parts.append(part)
        listfile = tmpdir / "parts.txt"
        listfile.write_text("".join(f"file '{p.name}'\n" for p in parts))
        argv = [CFG.ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "concat",
                "-safe", "0", "-i", str(listfile), "-c", "copy", str(dest)]
        res = subprocess.run(argv, capture_output=True, text=True)
        if res.returncode != 0:
            raise MediaError(f"concat failed: {res.stderr.strip()[:300]}")
    finally:
        for f in sorted(tmpdir.glob("*")):
            f.unlink(missing_ok=True)
        tmpdir.rmdir()
    return dest


def contact_sheet(path: Path, times: list[float], dest: Path, *, cols: int = 4,
                  tile_w: int = 320) -> Path:
    """A grid of stills at the given times, as one JPEG.

    This is what goes to the video model: a handful of tiles per decision costs
    a fraction of what a video tensor costs, and the model reads the grid in
    reading order, which is all the temporal ordering the relevance call needs.
    """
    if not times:
        raise MediaError("contact sheet needs at least one timestamp")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmpdir = dest.parent / f".{dest.stem}_tiles"
    tmpdir.mkdir(exist_ok=True)
    try:
        tiles = []
        for i, t in enumerate(times):
            tile = tmpdir / f"{i:03d}.jpg"
            try:
                still(path, t, tile, width=tile_w, quality=5)
            except MediaError:
                continue
            tiles.append(tile)
        if not tiles:
            raise MediaError("no frames could be decoded for the contact sheet")
        rows = (len(tiles) + cols - 1) // cols
        argv = [CFG.ffmpeg, "-nostdin", "-v", "error", "-y"]
        for tile in tiles:
            argv += ["-i", str(tile)]
        argv += ["-filter_complex", f"tile={cols}x{rows}:margin=4:padding=4:color=black",
                 "-frames:v", "1", "-q:v", "4", str(dest)]
        res = subprocess.run(argv, capture_output=True, text=True)
        if res.returncode != 0:
            raise MediaError(f"tile failed: {res.stderr.strip()[:300]}")
    finally:
        for f in sorted(tmpdir.glob("*")):
            f.unlink(missing_ok=True)
        tmpdir.rmdir()
    return dest


def find_videos(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in VIDEO_SUFFIXES else []
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
                  and not p.name.startswith("."))
