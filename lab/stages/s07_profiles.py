"""Stage 07 - one durable profile per person, across every match watched.

Pooling matters because the interesting metrics are ceilings. A maximum speed
seen once in ninety minutes is a sample of a distribution, and the more matches
that go in, the closer the best of them gets to the real ceiling. Rates are the
opposite: they are averaged, weighted by how long we actually watched.

Linking is deliberately timid. A name links across matches; a squad number links
only within the same club, because number seven exists at every club in the
world. Anything else stays as its own profile and says why.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .. import schema, store

# Ceilings: pool by taking the best observation, never the mean.
CEILING = {"v_max", "v_max_kmh", "a_max", "a_peak", "f0", "v0", "p_max", "rf_peak",
           "knee_ext_vel", "hip_ext_vel", "knee_flex_swing", "hip_rom", "stride_freq",
           "stride_len", "approach_speed_p95"}
FLOOR = {"tau", "d_peak", "cod_deficit", "cod_speed_loss", "cod_asymmetry",
         "gait_asymmetry", "contact_ratio", "d_deficit", "trunk_lean_max"}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-") or "unknown"


def _identity_key(person: dict, club: str | None) -> str:
    if person.get("name"):
        return f"n:{slug(person['name'])}"
    if person.get("number") is not None and club:
        return f"c:{slug(club)}:{person['team']}:{person['number']}"
    return ""


#: An anonymous track shorter than this is a fragment, not a person. It becomes
#: a counted discard rather than a profile card, because a tracker that breaks a
#: player into fourteen pieces should not produce fourteen players. Anything
#: with a name or a squad number is kept however short - that is a real person
#: we simply did not watch for long.
FRAGMENT_FLOOR_S = 25.0


def run(*, club: str | None = None) -> dict:
    """Rebuild every profile from every match's metrics artifact."""
    groups: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    loose: list[tuple[str, dict]] = []
    for m in store.list_matches():
        met = store.get_stage(m["id"], "metrics")
        if not met:
            continue
        for person in met["people"]:
            key = _identity_key(person, club)
            (groups[key] if key else loose).append((m["id"], person))

    built = []
    for key, entries in groups.items():
        built.append(_build(key, entries))
    fragments = 0
    fragment_s = 0.0
    for mid, person in loose:
        seconds = (person["metrics"].get("obs_minutes", {}).get("v") or 0.0) * 60.0
        if seconds < FRAGMENT_FLOOR_S:
            fragments += 1
            fragment_s += seconds
            continue
        built.append(_build(f"u:{mid}:{person['key']}", [(mid, person)],
                            unlinked=True))

    existing = {p["id"] for p in store.list_players()}
    written = set()
    for profile in built:
        store.put_player(profile["id"], profile)
        written.add(profile["id"])
    for stale in existing - written:
        store.player_path(stale).unlink(missing_ok=True)

    return {"n_profiles": len(built), "n_linked": len(groups),
            "n_unlinked": len(built) - len(groups),
            "n_fragments_discarded": fragments,
            "fragment_minutes_discarded": round(fragment_s / 60.0, 1),
            "fragment_floor_s": FRAGMENT_FLOOR_S,
            "removed": sorted(existing - written)}


def _build(key: str, entries: list[tuple[str, dict]], *, unlinked: bool = False) -> dict:
    pid = slug(key.replace(":", "-"))
    first = entries[0][1]
    name = next((p.get("name") for _, p in entries if p.get("name")), None)

    observed = sum((p["metrics"].get("obs_minutes", {}).get("v") or 0.0)
                   for _, p in entries)
    pooled: dict[str, dict] = {}
    for metric_key in schema.CATALOGUE:
        vals = []
        for mid, p in entries:
            entry = p["metrics"].get(metric_key)
            if not entry or entry.get("v") is None:
                continue
            weight = p["metrics"].get("obs_minutes", {}).get("v") or 1.0
            vals.append((float(entry["v"]), weight, entry.get("p"), mid))
        if not vals:
            reasons = [p["metrics"].get(metric_key, {}).get("n")
                       for _, p in entries if p["metrics"].get(metric_key)]
            reason = next((r for r in reasons if r), "not observed in any match")
            pooled[metric_key] = {**schema.value(metric_key, None), "n": reason}
            continue
        xs = np.array([v for v, _, _, _ in vals])
        ws = np.array([w for _, w, _, _ in vals])
        if metric_key in CEILING:
            v = float(xs.max())
            how = f"best of {len(xs)}"
        elif metric_key in FLOOR:
            v = float(xs.min())
            how = f"best of {len(xs)}"
        elif metric_key == "obs_minutes":
            v = float(xs.sum())
            how = f"total across {len(xs)} matches"
        else:
            v = float((xs * ws).sum() / max(1e-9, ws.sum()))
            how = f"observation-weighted mean of {len(xs)}"
        prov = "modelled" if any(p == "modelled" for _, _, p, _ in vals) else \
            schema.CATALOGUE[metric_key].provenance
        pooled[metric_key] = {**schema.value(metric_key, v, prov),
                              "n": how,
                              "spread": round(float(xs.std()), 3) if len(xs) > 1 else 0.0,
                              "matches": len(xs)}

    bands = {k: schema.band(k, m["v"]) for k, m in pooled.items() if m.get("v") is not None}
    profile = {
        "id": pid,
        "name": name,
        "display": name or (f"{first.get('team', '?')} #{first['number']}"
                            if first.get("number") is not None
                            else f"unidentified {first['key']}"),
        "identified": bool(name) or first.get("number") is not None,
        "unlinked": unlinked,
        "team": first.get("team"),
        "number": next((p.get("number") for _, p in entries if p.get("number") is not None), None),
        "position": next((p.get("position") for _, p in entries if p.get("position")), None),
        "photo": next((p.get("photo") for _, p in entries if p.get("photo")), None),
        "age": next((p.get("age") for _, p in entries if p.get("age")), None),
        "height_cm": next((p.get("height_cm") for _, p in entries if p.get("height_cm")), None),
        "mass_kg": next((p.get("mass_kg") for _, p in entries if p.get("mass_kg")), None),
        "matches": [{"match_id": mid, "key": p["key"],
                     "minutes": round(p["metrics"].get("obs_minutes", {}).get("v") or 0.0, 1),
                     "efforts": p.get("efforts", {})}
                    for mid, p in entries],
        "observed_minutes": round(observed, 1),
        "metrics": pooled,
        "bands": bands,
        "confidence": _confidence(observed, len(entries)),
    }
    if unlinked:
        profile["note"] = ("no name and no club context, so this player could not be "
                           "linked to any other match")
    return profile


def _confidence(minutes: float, matches: int) -> dict:
    """How much of this profile to believe, stated rather than implied."""
    if minutes >= 270 and matches >= 3:
        level, why = "high", "three or more matches and over 270 observed minutes"
    elif minutes >= 90:
        level, why = "medium", f"{minutes:.1f} observed minutes across {matches} match(es)"
    else:
        level, why = "low", (f"only {minutes:.1f} observed minutes; ceilings are "
                             "almost certainly under-reported")
    return {"level": level, "why": why, "minutes": round(minutes, 1), "matches": matches}
