"""Paths, remote-GPU settings and model choices. Everything overridable by env."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA = Path(os.environ.get("KLAB_DATA", ROOT / "data"))
STORE = Path(os.environ.get("KLAB_STORE", ROOT / "store"))
WORK = Path(os.environ.get("KLAB_WORK", ROOT / "work"))
KNOWLEDGE = ROOT / "lab" / "knowledge"

VIDEOS = DATA / "videos"
MATCHES = STORE / "matches"
PLAYERS = STORE / "players"
MEDIA = STORE / "media"  # player photos, crop montages, clip thumbnails

for _p in (DATA, STORE, WORK, VIDEOS, MATCHES, PLAYERS, MEDIA):
    _p.mkdir(parents=True, exist_ok=True)


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Remote:
    """The RTX PRO 6000 Blackwell box, reached over Tailscale.

    Two ways to talk to it, in order of preference:
      * ``endpoint`` - an OpenAI-compatible server (vLLM / SGLang / llama-server)
        already listening on the box. Cheapest and fastest when it exists.
      * ``ssh`` - we push ``remote/worker.py`` and drive it job by job. This is
        the path that works today: the box runs Windows, has no WSL, and vLLM
        has no native Windows build.
    """

    host: str = os.environ.get("KLAB_GPU_HOST", "100.119.241.60")
    user: str = os.environ.get("KLAB_GPU_USER", "luispinamora")
    key: str = os.environ.get("KLAB_GPU_KEY", str(Path.home() / ".ssh" / "id_ed25519"))
    python: str = os.environ.get("KLAB_GPU_PYTHON", r"C:\pytools\tools\python.exe")
    # Relative to the SSH session's landing directory, which is the user
    # profile. Absolute Windows paths survive neither scp's parsing nor
    # %USERPROFILE% expansion in a one-shot cmd, and the profile directory on
    # this box has a machine-name suffix that is easy to get wrong.
    workdir: str = os.environ.get("KLAB_GPU_WORKDIR", "klab")
    endpoint: str = os.environ.get("KLAB_VLM_ENDPOINT", "")
    enabled: bool = _env_bool("KLAB_GPU", True)

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"

    def ssh_argv(self, command: str, timeout: int = 20) -> list[str]:
        return [
            "ssh", "-i", self.key,
            "-o", "IdentitiesOnly=yes",
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout={timeout}",
            self.target, command,
        ]


@dataclass
class Models:
    """What runs where, and why.

    ``docs/MODELS.md`` carries the evidence behind each of these.
    """

    # The relevance filter and player identification.
    #
    # Default is the 8B: it is the model this box has been proven on, and the
    # relevance call is a seven-way label on a four-frame contact sheet, which
    # does not need a frontier model. Set KLAB_VLM to
    # Qwen/Qwen3-VL-30B-A3B-Instruct for the harder job - reading a 20 px squad
    # number off a broadcast crop - where the extra capacity earns its keep and
    # the MoE's 3B active parameters keep the per-call cost close to the 8B's.
    # docs/MODELS.md carries the comparison.
    vlm: str = os.environ.get("KLAB_VLM", "Qwen/Qwen3-VL-8B-Instruct")
    vlm_load: str = os.environ.get("KLAB_VLM_LOAD", "4bit")  # 4bit | 8bit | bf16 | fp8

    # Promptable segmentation + multi-object tracking of players and the ball.
    sam: str = os.environ.get("KLAB_SAM", "facebook/sam3.1")
    sam_variant: str = os.environ.get("KLAB_SAM_VARIANT", "multiplex")

    # 2D skeletons. rtmlib runs these on ONNX Runtime, locally or remote.
    # Halpe-26 rather than COCO-17: it carries heel and toe, and foot contact is
    # the difference between a stride estimate and a guess.
    pose: str = os.environ.get("KLAB_POSE", "rtmpose-x")


POSE_MODELS = {
    # input is (width, height) as rtmlib wants it, which is the reverse of how
    # the checkpoint names read.
    "rtmpose-m": {
        "url": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip"),
        "input": (192, 256), "note": "~34 ms/box on Apple silicon"},
    "rtmpose-l": {
        "url": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230606.zip"),
        "input": (288, 384), "note": "~101 ms/box"},
    "rtmpose-x": {
        "url": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"),
        "input": (288, 384), "note": "~146 ms/box; the default"},
}


@dataclass
class Tuning:
    """Numbers a lab operator may reasonably want to move."""

    # s01 relevance filter
    scan_fps: float = 0.5           # frames per second handed to the VLM
    window_s: float = 8.0           # seconds of footage per VLM decision
    keep_pad_s: float = 1.0         # pad kept segments on both sides
    min_segment_s: float = 4.0      # drop kept runs shorter than this
    bridge_gap_s: float = 3.0       # merge kept runs separated by less than this

    # s02 segmentation
    seg_fps: float = 12.5           # SAM 3.1 propagation rate
    max_players: int = 30

    # s04 pose
    pose_fps: float = 25.0
    min_box_h: int = 48             # px; below this a skeleton is noise

    # s06 metrics
    smooth_hz: float = 2.0          # Butterworth cutoff on pitch-space position
    sprint_min_speed: float = 5.5   # m/s to count as a sprint effort
    accel_min: float = 2.0          # m/s^2 to count as an acceleration effort
    decel_min: float = -2.5         # m/s^2 to count as a deceleration effort
    cod_min_angle: float = 45.0     # degrees of heading change for a COD event
    cod_min_entry: float = 3.0      # m/s entering the turn

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__annotations__}


@dataclass
class Config:
    remote: Remote = field(default_factory=Remote)
    models: Models = field(default_factory=Models)
    tuning: Tuning = field(default_factory=Tuning)

    ffmpeg: str = os.environ.get("KLAB_FFMPEG", shutil.which("ffmpeg") or "ffmpeg")
    ffprobe: str = os.environ.get("KLAB_FFPROBE", shutil.which("ffprobe") or "ffprobe")
    # Set KLAB_OFFLINE=1 to forbid every outbound call (roster and photo lookup).
    offline: bool = _env_bool("KLAB_OFFLINE", False)

    def overrides(self) -> dict:
        """Operator overrides from store/settings.json, if any."""
        path = STORE / "settings.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}

    def apply_overrides(self) -> "Config":
        for section, values in self.overrides().items():
            target = getattr(self, section, None)
            if target is None or not isinstance(values, dict):
                continue
            for k, v in values.items():
                if hasattr(target, k):
                    setattr(target, k, v)
        return self


CFG = Config().apply_overrides()
