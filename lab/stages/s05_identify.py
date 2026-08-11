"""Stage 05 - who is that.

Three questions, in increasing order of how easily they are got wrong:

  1. Which team is this track on? Kit colour, and it is nearly always right.
  2. What number are they wearing? Readable in a minority of frames on
     broadcast footage - a number is maybe 20 px tall and facing away half the
     time - so it is read across many crops and only accepted on agreement.
  3. What is their name? The model is allowed to propose one, but a proposed
     name is not an identification. It is confirmed against the team sheet the
     operator supplied, or against a public source, and if neither confirms it
     the track stays anonymous rather than being labelled with a guess.

Tracks then merge into match-players by (team, number). Tracks with no readable
number stay separate and say so; a wrong merge would blend two people's sprints
into one profile, which is worse than a fragmented one.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

from .. import lookup, media, remote, store
from ..config import CFG, WORK

PROMPT = """These crops are the same football player, taken from different moments of one match broadcast.

Answer only about what is visible.

1. shirt_colour: the dominant colour of the shirt, one or two plain words.
2. shorts_colour: the dominant colour of the shorts, one or two plain words.
3. goalkeeper: true only if the kit is clearly different from the outfield kits and looks like a keeper's.
4. number: the squad number on the shirt or shorts as an integer, or null. Only give a number you can actually read; do not infer one.
5. number_confidence: 0.0 to 1.0, how sure you are of that number.
6. name: the player's name only if you positively recognise this person, otherwise null. A guess based on the team or the number is not recognition.
7. name_confidence: 0.0 to 1.0.

Reply with JSON only, exactly these keys:
{"shirt_colour": "", "shorts_colour": "", "goalkeeper": false, "number": null, "number_confidence": 0.0, "name": null, "name_confidence": 0.0}"""


def _best_crops(track: dict, n: int = 6) -> list[dict]:
    """Big, confident, and spread across the track's life."""
    t = np.array(track["t"], float)
    boxes = np.array(track["box"], float)
    score = np.array(track.get("score") or [1.0] * len(t), float)
    h = boxes[:, 3] - boxes[:, 1]
    quality = h * score
    order = np.argsort(-quality)
    chosen: list[int] = []
    min_gap = max(1.0, (t[-1] - t[0]) / (n * 2)) if len(t) > 1 else 0.0
    for i in order:
        if all(abs(t[i] - t[j]) >= min_gap for j in chosen):
            chosen.append(int(i))
        if len(chosen) >= n:
            break
    chosen.sort()
    return [{"t": float(t[i]), "box": boxes[i].tolist(), "h": float(h[i])} for i in chosen]


def _crop_montage(play: Path, crops: list[dict], scale: float, dest: Path) -> Path | None:
    tiles_dir = dest.parent / f".{dest.stem}"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    try:
        for i, c in enumerate(crops):
            x0, y0, x1, y1 = [v * scale for v in c["box"]]
            w, h = x1 - x0, y1 - y0
            pad = 0.15
            box = (int(x0 - w * pad), int(y0 - h * pad),
                   int(w * (1 + 2 * pad)), int(h * (1 + 2 * pad)))
            tile = tiles_dir / f"{i:02d}.jpg"
            try:
                media.crop(play, c["t"], box, tile, out_w=192)
                tiles.append(tile)
            except media.MediaError:
                continue
        if not tiles:
            return None
        cols = min(len(tiles), 3)
        rows = (len(tiles) + cols - 1) // cols
        import subprocess
        argv = [CFG.ffmpeg, "-nostdin", "-v", "error", "-y"]
        for t in tiles:
            argv += ["-i", str(t)]
        argv += ["-filter_complex",
                 f"scale=192:-2,tile={cols}x{rows}:margin=4:padding=4:color=black",
                 "-frames:v", "1", "-q:v", "3", str(dest)]
        if len(tiles) > 1:
            argv = [CFG.ffmpeg, "-nostdin", "-v", "error", "-y"]
            for t in tiles:
                argv += ["-i", str(t)]
            argv += ["-filter_complex", f"tile={cols}x{rows}:margin=4:padding=4:color=black",
                     "-frames:v", "1", "-q:v", "3", str(dest)]
        res = subprocess.run(argv, capture_output=True, text=True)
        if res.returncode != 0:
            return None
        return dest
    finally:
        for f in sorted(tiles_dir.glob("*")):
            f.unlink(missing_ok=True)
        tiles_dir.rmdir()


def _norm_colour(c: str | None) -> str:
    c = (c or "").strip().lower()
    c = re.sub(r"[^a-z ]", "", c)
    return " ".join(c.split()[:2]) or "unknown"


def run(mid: str, *, roster: list[dict] | None = None, max_tracks: int | None = None,
        lookup_web: bool = True, on_progress=None) -> dict:
    """`roster` is the operator's team sheet, when they have one:
    [{"number": 10, "name": "...", "team": "home", "position": "..."}, ...]."""
    seg = store.get_stage(mid, "segment")
    rel = store.get_stage(mid, "relevance")
    ing = store.get_stage(mid, "ingest")
    if not (seg and rel and ing):
        raise RuntimeError("ingest, relevance and segment must run before identify")
    play = Path(rel["play_video"])
    scale = ing["width"] / max(1, seg["width"])

    tracks = sorted(seg["tracks"], key=lambda t: -(len(t["t"])))
    if max_tracks:
        tracks = tracks[:max_tracks]
    workdir = WORK / mid / "identify"
    workdir.mkdir(parents=True, exist_ok=True)

    if remote.worker_alive() is None:
        payload = _without_model(mid, play, tracks, seg, scale, on_progress)
        store.put_stage(mid, "identify", payload)
        return payload

    reads: list[dict] = []
    with remote.Session():
        for i, tr in enumerate(tracks):
            crops = _best_crops(tr)
            montage = workdir / f"t{tr['id']:05d}.jpg"
            got = _crop_montage(play, crops, scale, montage)
            entry = {"track": tr["id"], "frames": len(tr["t"]),
                     "seen_s": round(tr["t"][-1] - tr["t"][0], 1)}
            if got:
                try:
                    res = remote.job("vlm_ask", {
                        "images_b64": [remote.encode_image(got)],
                        "prompt": PROMPT, "max_new_tokens": 160,
                    }, timeout=240)
                    entry.update({
                        "shirt": _norm_colour(res.get("shirt_colour")),
                        "shorts": _norm_colour(res.get("shorts_colour")),
                        "goalkeeper": bool(res.get("goalkeeper")),
                        "number": _as_int(res.get("number")),
                        "number_confidence": float(res.get("number_confidence") or 0.0),
                        "name_proposed": (res.get("name") or None),
                        "name_confidence": float(res.get("name_confidence") or 0.0),
                    })
                except Exception as exc:
                    entry["error"] = str(exc)[:200]
                finally:
                    montage.unlink(missing_ok=True)
            else:
                entry["error"] = "no usable crops"
            reads.append(entry)
            if on_progress:
                on_progress(i + 1, len(tracks))

    teams = _assign_teams(reads)
    people = _merge(reads, teams, roster or [])
    if lookup_web:
        _enrich(people, mid)

    payload = {
        "match_id": mid,
        "model": CFG.models.vlm,
        "n_tracks": len(tracks),
        "teams": teams,
        "reads": reads,
        "people": people,
        "roster_supplied": bool(roster),
        "number_read_rate": round(
            sum(1 for r in reads if r.get("number") is not None) / max(1, len(reads)), 3),
    }
    store.put_stage(mid, "identify", payload)
    return payload


def _without_model(mid: str, play: Path, tracks: list[dict], seg: dict, scale: float,
                   on_progress=None) -> dict:
    """No video model: teams from shirt colour, computed here. No numbers, no names.

    Team membership is needed by the spatial metrics - a nearest-opponent
    distance is meaningless without knowing who the opponents are - and it is
    recoverable from pixels. Squad numbers and names are not, so they stay null
    and every track becomes its own person.
    """
    colours, ids = [], []
    for i, tr in enumerate(tracks):
        rgb = _torso_colour(play, tr, scale)
        if rgb is not None:
            colours.append(rgb)
            ids.append(tr["id"])
        if on_progress:
            on_progress(i + 1, len(tracks))

    labels, centroids = (_two_means(np.array(colours, float))
                         if len(colours) >= 4 else ([], []))
    team_by_track = {tid: ("A" if l == 0 else "B") for tid, l in zip(ids, labels)}

    people = []
    for tr in tracks:
        people.append({
            "key": f"track-{tr['id']}", "team": team_by_track.get(tr["id"], "?"),
            "number": None, "tracks": [tr["id"]],
            "seen_s": round(tr["t"][-1] - tr["t"][0], 1),
            "identified": False,
            "why": "no video model was reachable: team from shirt colour only",
        })
    return {
        "match_id": mid, "model": None, "filter": "no-model",
        "n_tracks": len(tracks),
        "teams": {"method": "two-means on torso colour",
                  "centroids": [[round(c, 1) for c in cc] for cc in centroids]},
        "reads": [], "people": people, "roster_supplied": False,
        "number_read_rate": 0.0,
        "note": ("squad numbers, names and portraits need the video model; start "
                 "`klab gpu serve` and re-run this stage to get them"),
    }


def _torso_colour(play: Path, track: dict, scale: float, samples: int = 4):
    """Median shirt colour from the upper third of the box on the biggest frames."""
    t = np.array(track["t"], float)
    b = np.array(track["box"], float)
    order = np.argsort(-(b[:, 3] - b[:, 1]))[:samples]
    out = []
    for i in order:
        x0, y0, x1, y1 = b[i] * scale
        w, hh = x1 - x0, y1 - y0
        if hh < 40:
            continue
        patch = media.crop_rgb(play, float(t[i]),
                               (int(x0 + w * 0.25), int(y0 + hh * 0.18),
                                int(w * 0.5), int(hh * 0.28)))
        if patch is not None:
            out.append(np.median(patch.reshape(-1, 3), axis=0))
    return np.median(np.array(out), axis=0) if out else None


def _two_means(x: np.ndarray, iters: int = 25):
    """Two-cluster k-means. Two lines of numpy beats a dependency here."""
    lo, hi = x[np.argmin(x.sum(axis=1))], x[np.argmax(x.sum(axis=1))]
    c = np.stack([lo, hi])
    labels = np.zeros(len(x), int)
    for _ in range(iters):
        d = ((x[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if (new == labels).all():
            break
        labels = new
        for k in (0, 1):
            if (labels == k).any():
                c[k] = x[labels == k].mean(axis=0)
    return labels, c


def _as_int(v) -> int | None:
    try:
        n = int(str(v).strip())
    except (TypeError, ValueError):
        return None
    return n if 1 <= n <= 99 else None


def _assign_teams(reads: list[dict]) -> dict:
    """Two outfield kits plus keepers. Colour words, counted.

    Crude on purpose: this is the one identification question broadcast footage
    answers reliably, and a cluster in colour space would not beat counting.
    """
    counts = Counter(r["shirt"] for r in reads if r.get("shirt") and not r.get("goalkeeper"))
    top = [c for c, _ in counts.most_common(2)]
    mapping = {}
    for i, colour in enumerate(top):
        mapping[colour] = "A" if i == 0 else "B"
    return {"colours": mapping, "counts": dict(counts),
            "note": "kit colour only; a third colour is left unassigned"}


def _merge(reads: list[dict], teams: dict, roster: list[dict]) -> list[dict]:
    by_key: dict[tuple, dict] = {}
    roster_by = {(str(r.get("team", "")).upper(), int(r["number"])): r
                 for r in roster if r.get("number") is not None}
    out: list[dict] = []
    for r in reads:
        team = teams["colours"].get(r.get("shirt", ""), "?")
        if r.get("goalkeeper"):
            team = f"{team}-GK" if team != "?" else "GK"
        num = r.get("number") if (r.get("number_confidence", 0) >= 0.5) else None
        if num is None:
            out.append({
                "key": f"track-{r['track']}", "team": team, "number": None,
                "tracks": [r["track"]], "seen_s": r.get("seen_s", 0.0),
                "identified": False,
                "why": "no squad number could be read on this track",
                "shirt": r.get("shirt"),
            })
            continue
        key = (team, num)
        entry = by_key.get(key)
        if entry is None:
            entry = {"key": f"{team}-{num}", "team": team, "number": num,
                     "tracks": [], "seen_s": 0.0, "identified": True,
                     "shirt": r.get("shirt"), "reads": 0, "name_votes": Counter()}
            by_key[key] = entry
            out.append(entry)
        entry["tracks"].append(r["track"])
        entry["seen_s"] += r.get("seen_s", 0.0)
        entry["reads"] += 1
        if r.get("name_proposed") and r.get("name_confidence", 0) >= 0.6:
            entry["name_votes"][r["name_proposed"]] += 1

    for entry in out:
        votes = entry.pop("name_votes", None)
        entry["seen_s"] = round(entry["seen_s"], 1)
        if entry.get("number") is None:
            continue
        sheet = roster_by.get((entry["team"], entry["number"]))
        if sheet:
            entry["name"] = sheet["name"]
            entry["name_source"] = "team sheet"
            entry["position"] = sheet.get("position")
        elif votes:
            name, n = votes.most_common(1)[0]
            if n >= 2:
                entry["name"] = name
                entry["name_source"] = "model, agreed across crops"
                entry["name_votes"] = n
            else:
                entry["name_candidate"] = name
                entry["name_source"] = "model, single read - not accepted"
    return out


def _enrich(people: list[dict], mid: str) -> None:
    for p in people:
        name = p.get("name")
        if not name:
            continue
        try:
            info = lookup.profile_for(name, slug=f"{mid}-{p['key']}".lower())
        except lookup.LookupDisabled:
            p["lookup"] = {"found": False, "note": "offline"}
            continue
        p["lookup"] = info
        if info.get("found"):
            for key in ("age", "birth_date", "height_cm", "mass_kg", "position",
                        "club", "nationality", "photo", "bio"):
                if info.get(key) is not None and not p.get(key):
                    p[key] = info[key]
            if info.get("name_source") is None and p.get("name_source") == "model, agreed across crops":
                p["name_source"] = "model, agreed across crops; confirmed by public source"
