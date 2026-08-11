"""The fallback detection tier, and the tracker both tiers share.

SAM 3.1 gives per-pixel masks and stable ids from a concept prompt, and it is
the tier we want. It is also gated weights on a remote Windows box. So there is
a second tier that runs anywhere torchvision runs, including this Mac: a
detector plus an IoU/velocity tracker. Consumers read `has_mask` and behave
accordingly - masks buy a better foot-contact point, nothing else downstream
depends on them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


def centre(b: Box) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def foot(b: Box) -> tuple[float, float]:
    """Where the player meets the ground: bottom-centre of the box.

    Every pitch-space measurement hangs off this point, so it is worth being
    explicit that it is an approximation - a player mid-stride has one foot
    forward of it, and a player in the air has none on the ground at all.
    """
    return (b[0] + b[2]) / 2, b[3]


@dataclass
class Track:
    id: int
    cls: str
    t: list[float] = field(default_factory=list)
    box: list[Box] = field(default_factory=list)
    score: list[float] = field(default_factory=list)
    seg: list[int] = field(default_factory=list)
    misses: int = 0
    vel: tuple[float, float] = (0.0, 0.0)

    @property
    def last_box(self) -> Box:
        return self.box[-1]

    def predict(self, dt: float) -> Box:
        x0, y0, x1, y1 = self.last_box
        vx, vy = self.vel
        return (x0 + vx * dt, y0 + vy * dt, x1 + vx * dt, y1 + vy * dt)

    def push(self, t: float, box: Box, score: float, seg: int) -> None:
        if self.t:
            dt = max(1e-3, t - self.t[-1])
            px, py = centre(self.last_box)
            cx, cy = centre(box)
            a = 0.6
            self.vel = (a * (cx - px) / dt + (1 - a) * self.vel[0],
                        a * (cy - py) / dt + (1 - a) * self.vel[1])
        self.t.append(t)
        self.box.append(box)
        self.score.append(score)
        self.seg.append(seg)
        self.misses = 0

    def as_dict(self) -> dict:
        return {
            "id": self.id, "cls": self.cls,
            "t": [round(v, 3) for v in self.t],
            "box": [[round(v, 1) for v in b] for b in self.box],
            "score": [round(v, 3) for v in self.score],
            "seg": self.seg,
        }


class Tracker:
    """Greedy IoU association with constant-velocity prediction.

    Deliberately simple, and deliberately conservative about identity: an
    association that is not obvious starts a new track. A broken track costs a
    little observed time; a wrong merge fabricates a sprint between two people.
    """

    def __init__(self, *, iou_gate: float = 0.3, max_misses: int = 8,
                 min_hits: int = 3):
        self.iou_gate = iou_gate
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self.done: list[Track] = []
        self._next = 1
        self._last_t: float | None = None
        self._seg: int | None = None

    def update(self, t: float, dets: list[tuple[Box, float, str]], seg: int = 0) -> None:
        # A cut between kept segments breaks motion continuity: retire everything.
        if self._seg is not None and seg != self._seg:
            self._retire_all()
            self._last_t = None
        self._seg = seg
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t

        live = self.tracks
        pairs = []
        for ti, tr in enumerate(live):
            # Predict from where each track was last seen, not from the frame
            # clock: a track that missed three frames must be extrapolated three
            # frames, and using a global dt would place it one frame ahead.
            pred = tr.predict(max(0.0, t - tr.t[-1]) if tr.t else dt)
            for di, (box, score, cls) in enumerate(dets):
                if cls != tr.cls:
                    continue
                v = iou(pred, box)
                if v >= self.iou_gate:
                    pairs.append((v, ti, di))
        pairs.sort(reverse=True)
        used_t: set[int] = set()
        used_d: set[int] = set()
        for v, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            box, score, cls = dets[di]
            live[ti].push(t, box, score, seg)
            used_t.add(ti)
            used_d.add(di)

        for ti, tr in enumerate(live):
            if ti not in used_t:
                tr.misses += 1
        for di, (box, score, cls) in enumerate(dets):
            if di in used_d:
                continue
            tr = Track(id=self._next, cls=cls)
            self._next += 1
            tr.push(t, box, score, seg)
            live.append(tr)

        keep = []
        for tr in live:
            (keep if tr.misses <= self.max_misses else self.done).append(tr)
        self.tracks = keep

    def _retire_all(self) -> None:
        self.done.extend(self.tracks)
        self.tracks = []

    def finish(self) -> list[Track]:
        self._retire_all()
        out = [tr for tr in self.done if len(tr.t) >= self.min_hits]
        out.sort(key=lambda tr: (tr.t[0], tr.id))
        return out


# ------------------------------------------------------------- local detector

_MODEL = None
_DEVICE = None

COCO_PERSON = 1
COCO_BALL = 37  # "sports ball"


def _load_local():
    global _MODEL, _DEVICE
    if _MODEL is not None:
        return _MODEL, _DEVICE
    import torch
    from torchvision.models.detection import (RetinaNet_ResNet50_FPN_V2_Weights,
                                              retinanet_resnet50_fpn_v2)
    _DEVICE = ("mps" if torch.backends.mps.is_available()
               else "cuda" if torch.cuda.is_available() else "cpu")
    weights = RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1
    _MODEL = retinanet_resnet50_fpn_v2(weights=weights, box_score_thresh=0.30)
    _MODEL.eval().to(_DEVICE)
    return _MODEL, _DEVICE


def detect_local(frames: list[np.ndarray], *, batch: int = 4,
                 person_thresh: float = 0.45,
                 ball_thresh: float = 0.35) -> list[list[tuple[Box, float, str]]]:
    """Boxes for a list of RGB frames. ~260 ms/frame on Apple silicon."""
    import torch
    model, device = _load_local()
    out: list[list[tuple[Box, float, str]]] = []
    with torch.inference_mode():
        for i in range(0, len(frames), batch):
            chunk = frames[i:i + batch]
            tensors = [torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1)
                       .float().div_(255.0).to(device) for f in chunk]
            for res in model(tensors):
                dets: list[tuple[Box, float, str]] = []
                boxes = res["boxes"].cpu().numpy()
                scores = res["scores"].cpu().numpy()
                labels = res["labels"].cpu().numpy()
                for b, s, l in zip(boxes, scores, labels):
                    if l == COCO_PERSON and s >= person_thresh:
                        dets.append((tuple(float(v) for v in b), float(s), "player"))
                    elif l == COCO_BALL and s >= ball_thresh:
                        dets.append((tuple(float(v) for v in b), float(s), "ball"))
                out.append(dets)
    return out


def stature_scale(boxes: list[Box], *, stature_m: float = 1.81) -> dict:
    """Metres per pixel as a function of image row, from player box heights.

    The honest fallback when nobody has surveyed the camera. Under a pinhole
    camera looking at a plane, the image height of an object of fixed real
    height varies linearly with image row, so a robust line through
    (foot row, box height) gives a scale field. Its accuracy is bounded by how
    well the squad's real statures cluster, which is why every metric derived
    from it is tagged modelled rather than measured.
    """
    if len(boxes) < 30:
        return {"ok": False, "reason": f"only {len(boxes)} boxes; need 30"}
    rows = np.array([b[3] for b in boxes])
    hs = np.array([b[3] - b[1] for b in boxes])
    keep = (hs > 12) & (hs < 400)
    rows, hs = rows[keep], hs[keep]
    if len(rows) < 30:
        return {"ok": False, "reason": "too few usable boxes after filtering"}
    # Robust line fit: median of slopes from widely separated row bins.
    order = np.argsort(rows)
    rows, hs = rows[order], hs[order]
    n = len(rows)
    lo = slice(0, max(5, n // 5))
    hi = slice(n - max(5, n // 5), n)
    r0, h0 = float(np.median(rows[lo])), float(np.median(hs[lo]))
    r1, h1 = float(np.median(rows[hi])), float(np.median(hs[hi]))
    if abs(r1 - r0) < 1e-6 or h0 <= 0 or h1 <= 0:
        return {"ok": False, "reason": "degenerate row spread"}
    slope = (h1 - h0) / (r1 - r0)
    intercept = h0 - slope * r0
    resid = hs - (slope * rows + intercept)
    rms_px = float(np.sqrt(np.mean(resid ** 2)))
    return {
        "ok": True, "slope": slope, "intercept": intercept,
        "stature_m": stature_m, "n": int(n),
        "rms_height_px": round(rms_px, 2),
        "rel_error": round(rms_px / max(1e-6, float(np.median(hs))), 4),
    }


def scale_at(model: dict, row: float) -> float:
    """Metres per pixel at an image row, from `stature_scale`."""
    h = model["slope"] * row + model["intercept"]
    if h <= 1e-6:
        return math.nan
    return model["stature_m"] / h
