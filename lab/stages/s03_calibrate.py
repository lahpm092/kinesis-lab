"""Stage 03 - turn image pixels into pitch metres.

Speed, acceleration and every distance downstream depend on this stage and on
nothing else, so it publishes its own error and refuses to pretend.

Two paths:

  survey    The operator marks four or more pitch landmarks in the UI - corners,
            penalty-box corners, centre-circle tangents. A homography is fitted
            and scored by holding points out. This is the path a lab uses: the
            camera does not move between fixtures, so it is marked once per
            venue. Result is `measured`.

  stature   No landmarks. Metres per pixel is recovered from how tall players
            appear at each image row, given an assumed squad stature. Result is
            `modelled`, its relative error is published, and the UI says so
            wherever a number depends on it.

There is no third path where we guess a homography from line detection and call
it measured. That was tried in the predecessor project: a line fit reported an
RMS of 0.13 m and was 23 m out against ground truth, because self-consistency is
not accuracy.
"""
from __future__ import annotations

import math

import numpy as np

from .. import detect, store

# A full-size pitch in metres, origin at the centre spot, x along the length.
PITCH_L, PITCH_W = 105.0, 68.0

LANDMARKS: dict[str, tuple[float, float]] = {
    "corner_tl": (-52.5, 34.0), "corner_tr": (52.5, 34.0),
    "corner_bl": (-52.5, -34.0), "corner_br": (52.5, -34.0),
    "halfway_top": (0.0, 34.0), "halfway_bottom": (0.0, -34.0),
    "centre_spot": (0.0, 0.0),
    "circle_left": (-9.15, 0.0), "circle_right": (9.15, 0.0),
    "circle_top": (0.0, 9.15), "circle_bottom": (0.0, -9.15),
    "box_l_tl": (-52.5, 20.16), "box_l_tr": (-36.0, 20.16),
    "box_l_bl": (-52.5, -20.16), "box_l_br": (-36.0, -20.16),
    "box_r_tl": (36.0, 20.16), "box_r_tr": (52.5, 20.16),
    "box_r_bl": (36.0, -20.16), "box_r_br": (52.5, -20.16),
    "six_l_tr": (-47.0, 9.16), "six_l_br": (-47.0, -9.16),
    "six_r_tl": (47.0, 9.16), "six_r_bl": (47.0, -9.16),
    "pen_spot_l": (-41.5, 0.0), "pen_spot_r": (41.5, 0.0),
}


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct linear transform, normalised. No OpenCV dependency needed here."""
    def normalise(p: np.ndarray):
        c = p.mean(axis=0)
        d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
        s = math.sqrt(2) / (d if d > 1e-9 else 1.0)
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        ph = np.hstack([p, np.ones((len(p), 1))]) @ T.T
        return ph[:, :2], T

    sn, Ts = normalise(src)
    dn, Td = normalise(dst)
    rows = []
    for (x, y), (u, v) in zip(sn, dn):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(rows))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.hstack([np.asarray(pts, float).reshape(-1, 2), np.ones((len(pts), 1))])
    q = p @ H.T
    w = q[:, 2:3]
    w[np.abs(w) < 1e-12] = 1e-12
    return q[:, :2] / w


def _score_holdout(src: np.ndarray, dst: np.ndarray) -> float | None:
    """Leave-one-out reprojection error in metres. Needs five points: four to
    fit and one to test, or the number is fitting error wearing a disguise."""
    if len(src) < 5:
        return None
    errs = []
    for i in range(len(src)):
        keep = [j for j in range(len(src)) if j != i]
        try:
            H = _homography(src[keep], dst[keep])
        except np.linalg.LinAlgError:
            continue
        pred = apply_h(H, src[i:i + 1])[0]
        errs.append(float(np.hypot(*(pred - dst[i]))))
    return float(np.median(errs)) if errs else None


def run(mid: str, *, points: list[dict] | None = None,
        stature_m: float = 1.81) -> dict:
    """`points` is [{"landmark": "corner_tl", "x": px, "y": px}, ...] in the
    coordinate space of the segment stage's frames."""
    seg = store.get_stage(mid, "segment")
    if not seg:
        raise RuntimeError(f"match {mid} has no tracks; run segment first")

    points = points or (store.get_stage(mid, "calibrate") or {}).get("points") or []
    named = [p for p in points if p.get("landmark") in LANDMARKS]

    if len(named) >= 4:
        src = np.array([[p["x"], p["y"]] for p in named], float)
        dst = np.array([LANDMARKS[p["landmark"]] for p in named], float)
        H = _homography(src, dst)
        fit = float(np.median(np.hypot(*(apply_h(H, src) - dst).T)))
        held = _score_holdout(src, dst)
        payload = {
            "method": "survey", "provenance": "measured",
            "points": named, "H": H.tolist(),
            "fit_error_m": round(fit, 3),
            "holdout_error_m": None if held is None else round(held, 3),
            "note": ("held-out median reprojection error" if held is not None else
                     "only four points: the fit error is self-consistency, not accuracy"),
        }
        store.put_stage(mid, "calibrate", payload)
        return payload

    boxes = [tuple(b) for tr in seg["tracks"] for b in tr["box"]]
    model = detect.stature_scale(boxes, stature_m=stature_m)
    payload = {
        "method": "stature", "provenance": "modelled",
        "points": named,
        "scale_model": model,
        "note": ("metres per pixel inferred from apparent player height; "
                 "assumes a mean stature of "
                 f"{stature_m:.2f} m. Mark four pitch landmarks to replace this "
                 "with a measured homography."),
    }
    if not model.get("ok"):
        payload["error"] = model.get("reason")
    else:
        payload["rel_error"] = model["rel_error"]
    store.put_stage(mid, "calibrate", payload)
    return payload


class Projector:
    """Image point -> pitch metres, whichever calibration exists.

    The stature path has no absolute pitch frame, only a local scale, so it
    returns metres in a camera-aligned plane. Distances and speeds are valid;
    absolute pitch coordinates are not, and `absolute` says which you have.
    """

    def __init__(self, cal: dict):
        self.cal = cal
        self.method = cal.get("method")
        self.H = np.array(cal["H"]) if cal.get("H") else None
        self.model = cal.get("scale_model")
        self.absolute = self.H is not None
        self.provenance = cal.get("provenance", "modelled")

    @property
    def ok(self) -> bool:
        return self.H is not None or bool(self.model and self.model.get("ok"))

    def error_m(self) -> float | None:
        if self.H is not None:
            return self.cal.get("holdout_error_m") or self.cal.get("fit_error_m")
        if self.model and self.model.get("ok"):
            return None
        return None

    def to_pitch(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, float).reshape(-1, 2)
        if self.H is not None:
            return apply_h(self.H, pts)
        if not (self.model and self.model.get("ok")):
            return np.full_like(pts, np.nan)
        # Locally linear: integrate the row-dependent scale along y, and apply
        # the scale at each point's own row along x.
        slope = self.model["slope"]
        icept = self.model["intercept"]
        s = self.model["stature_m"]
        x = pts[:, 0]
        y = pts[:, 1]
        hx = slope * y + icept
        hx = np.where(hx <= 1e-6, np.nan, hx)
        X = x * (s / hx)
        # Integral of s / (slope*y + icept) dy, so equal ground distances map to
        # equal metres regardless of where in the frame they happen.
        if abs(slope) < 1e-9:
            Y = y * (s / icept)
        else:
            Y = (s / slope) * np.log(np.maximum(1e-6, slope * y + icept))
        return np.stack([X, Y], axis=1)


def projector(mid: str) -> Projector | None:
    cal = store.get_stage(mid, "calibrate")
    return Projector(cal) if cal else None
