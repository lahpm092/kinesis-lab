"""Public-source lookup for a named player: photo, date of birth, stature,
position, club.

Wikipedia and Wikidata, because they need no key, state their licence, and give
a structured answer rather than a page to scrape. Everything that comes back is
tagged `referenced` when it reaches a profile - it is neither measured off the
footage nor an assumption we made, and the operator can see the source URL.

Why it matters beyond a nice picture: age is the single largest driver of a
transfer valuation and no camera can see it, and body mass and stature are the
two modelled inputs the sprint force-velocity profile needs. Pulling them from a
citable source moves three numbers out of guesswork.

KLAB_OFFLINE=1 disables every call here.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path

from .config import CFG, MEDIA

UA = "kinesis-lab/0.1 (performance lab tooling; contact: lab operator)"
TIMEOUT = 15


class LookupDisabled(RuntimeError):
    pass


def _get(url: str, params: dict | None = None) -> dict:
    if CFG.offline:
        raise LookupDisabled("KLAB_OFFLINE=1: outbound lookup is disabled")
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"user-agent": UA, "accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode())


def search_wikipedia(name: str, *, hint: str = "footballer") -> list[dict]:
    try:
        data = _get("https://en.wikipedia.org/w/api.php", {
            "action": "query", "list": "search", "format": "json",
            "srsearch": f"{name} {hint}".strip(), "srlimit": 5,
        })
    except Exception:
        return []
    return [{"title": r["title"], "snippet": re.sub(r"<[^>]+>", "", r.get("snippet", ""))}
            for r in data.get("query", {}).get("search", [])]


def summary(title: str) -> dict:
    try:
        data = _get("https://en.wikipedia.org/api/rest_v1/page/summary/"
                    + urllib.parse.quote(title.replace(" ", "_")))
    except Exception:
        return {}
    return {
        "title": data.get("title"),
        "description": data.get("description"),
        "extract": data.get("extract"),
        "url": (data.get("content_urls", {}).get("desktop", {}) or {}).get("page"),
        "thumbnail": (data.get("thumbnail") or {}).get("source"),
        "image": (data.get("originalimage") or {}).get("source"),
        "wikibase_item": data.get("wikibase_item"),
    }


WD_PROPS = {
    "P569": "birth_date",
    "P2048": "height_cm",
    "P2067": "mass_kg",
    "P413": "position_qid",
    "P54": "club_qid",
    "P27": "nationality_qid",
    "P741": "playing_hand_qid",
}


def wikidata(qid: str) -> dict:
    if not qid:
        return {}
    try:
        data = _get(f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json")
    except Exception:
        return {}
    ent = (data.get("entities") or {}).get(qid) or {}
    claims = ent.get("claims") or {}
    out: dict = {"qid": qid, "url": f"https://www.wikidata.org/wiki/{qid}"}
    labels_needed: list[str] = []
    for prop, key in WD_PROPS.items():
        stmts = claims.get(prop)
        if not stmts:
            continue
        val = (stmts[0].get("mainsnak") or {}).get("datavalue", {}).get("value")
        if val is None:
            continue
        if key == "birth_date" and isinstance(val, dict):
            raw = str(val.get("time", "")).lstrip("+")[:10]
            out["birth_date"] = raw
        elif key in ("height_cm", "mass_kg") and isinstance(val, dict):
            amount = float(str(val.get("amount", "0")).lstrip("+"))
            unit = str(val.get("unit", ""))
            if key == "height_cm" and unit.endswith("Q11573"):  # metres
                amount *= 100.0
            out[key] = round(amount, 1)
        elif key.endswith("_qid") and isinstance(val, dict):
            out[key] = val.get("id")
            labels_needed.append(val.get("id"))
    for qid2 in labels_needed:
        label = _label(qid2)
        if label:
            for key, v in list(out.items()):
                if v == qid2 and key.endswith("_qid"):
                    out[key[:-4].rstrip("_")] = label
    return out


_LABELS: dict[str, str] = {}


def _label(qid: str) -> str | None:
    if not qid:
        return None
    if qid in _LABELS:
        return _LABELS[qid]
    try:
        data = _get("https://www.wikidata.org/w/api.php", {
            "action": "wbgetentities", "ids": qid, "props": "labels",
            "languages": "en", "format": "json",
        })
        label = (((data.get("entities") or {}).get(qid) or {}).get("labels") or {}) \
            .get("en", {}).get("value")
    except Exception:
        label = None
    if label:
        _LABELS[qid] = label
    return label


def fetch_photo(url: str, dest_name: str) -> str | None:
    """Download a portrait into the store. Returns the store-relative path."""
    if CFG.offline or not url:
        return None
    dest = MEDIA / "players" / dest_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"user-agent": UA})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            data = resp.read()
        if len(data) < 512:
            return None
        dest.write_bytes(data)
    except Exception:
        return None
    return f"players/{dest_name}"


def age_from(birth_date: str | None, on: date | None = None) -> float | None:
    if not birth_date:
        return None
    try:
        born = datetime.strptime(birth_date[:10], "%Y-%m-%d").date()
    except ValueError:
        return None
    on = on or date.today()
    return round((on - born).days / 365.25, 1)


def profile_for(name: str, *, club: str | None = None, slug: str = "") -> dict:
    """One call: search, summarise, enrich, download the portrait."""
    out: dict = {"query": name, "found": False, "sources": []}
    if CFG.offline:
        out["note"] = "offline mode: no lookup performed"
        return out
    hits = search_wikipedia(name, hint=f"footballer {club or ''}".strip())
    if not hits:
        out["note"] = "no Wikipedia match"
        return out
    s = summary(hits[0]["title"])
    if not s.get("title"):
        out["note"] = "Wikipedia page could not be read"
        return out
    out.update({
        "found": True,
        "name": s["title"],
        "description": s.get("description"),
        "bio": (s.get("extract") or "")[:600],
        "candidates": [h["title"] for h in hits[:5]],
    })
    out["sources"].append({"kind": "wikipedia", "url": s.get("url")})
    wd = wikidata(s.get("wikibase_item") or "")
    if wd:
        out["sources"].append({"kind": "wikidata", "url": wd.get("url")})
        for key in ("birth_date", "height_cm", "mass_kg", "position", "club", "nationality"):
            if wd.get(key) is not None:
                out[key] = wd[key]
        out["age"] = age_from(wd.get("birth_date"))
    photo_url = s.get("thumbnail") or s.get("image")
    if photo_url:
        stem = slug or re.sub(r"[^a-z0-9]+", "-", s["title"].lower()).strip("-")
        suffix = Path(urllib.parse.urlparse(photo_url).path).suffix or ".jpg"
        got = fetch_photo(photo_url, f"{stem}{suffix}")
        if got:
            out["photo"] = got
            out["photo_source"] = photo_url
    return out
