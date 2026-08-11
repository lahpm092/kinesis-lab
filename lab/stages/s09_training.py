"""Stage 09 - the personalised regime.

Reads a profile, finds where that player's measured qualities sit against the
population, and turns the largest gaps into a training week the HPX lab can
actually run - because every protocol names the instrument that prescribes it
and the instrument that confirms it, and those instruments are the ones in the
lab's own equipment menu.

Two rules give the output its shape:

  The plan is built around affordances, not around numbers. A faster player is
  not the objective; the objective is a player who can take options in a match
  that they currently cannot reach. So the prescription is ordered by what the
  footage shows the player failing to do, and the perception-action work sits in
  the same plan as the sprinting rather than in an appendix.

  A protocol whose equipment the lab does not own is not hidden. It appears
  blocked, with the cost of unblocking it, so the plan doubles as the argument
  for the next piece of capital.
"""
from __future__ import annotations

import json

from .. import schema, store
from ..config import KNOWLEDGE
from . import s08_finance

# Where in a week each quality belongs relative to the match. MD-4 is the high
# load day, MD-1 is a primer, MD+1 is recovery.
DAY_PLAN = {
    "acceleration": ["MD-4", "MD-3"],
    "max_speed": ["MD-3"],
    "deceleration": ["MD-4"],
    "cod": ["MD-3", "MD-2"],
    "reactive_strength": ["MD-4", "MD-2"],
    "symmetry": ["MD-4", "MD-2", "MD+1"],
    "repeat_effort": ["MD-4"],
    "perception_action": ["MD-2", "MD-1", "MD+1"],
}

DAYS = ["MD+1", "MD+2", "MD-4", "MD-3", "MD-2", "MD-1", "MD"]

POSITION_BIAS = {
    "forward": {"max_speed": 1.3, "acceleration": 1.2, "cod": 1.1},
    "striker": {"max_speed": 1.3, "acceleration": 1.2, "cod": 1.1},
    "winger": {"max_speed": 1.35, "acceleration": 1.25, "cod": 1.2},
    "midfielder": {"repeat_effort": 1.3, "perception_action": 1.2, "cod": 1.1},
    "defender": {"deceleration": 1.3, "cod": 1.25, "perception_action": 1.15},
    "full-back": {"repeat_effort": 1.25, "max_speed": 1.2, "deceleration": 1.15},
    "centre-back": {"deceleration": 1.35, "perception_action": 1.2},
    "goalkeeper": {"reactive_strength": 1.3, "perception_action": 1.4},
}


def _knowledge(name: str) -> dict:
    return json.loads((KNOWLEDGE / name).read_text())


def _owned() -> dict[str, bool]:
    """Which equipment the lab has. The catalogue's default, overridden by
    store/settings.json so an operator can tick boxes as gear arrives."""
    lab = _knowledge("hpx_lab.json")
    owned = {e["id"]: bool(e.get("owned")) for e in lab["equipment"]}
    for eid, val in (store.settings().get("equipment_owned") or {}).items():
        owned[eid] = bool(val)
    return owned


def quality_scores(profile: dict) -> dict:
    """0-100 per quality, from the driver metrics that were measurable."""
    protocols = _knowledge("protocols.json")
    metrics = profile.get("metrics", {})
    out = {}
    for qid, q in protocols["qualities"].items():
        scores, missing = [], []
        for key in q["drivers"]:
            entry = metrics.get(key) or {}
            s = s08_finance._score(key, entry.get("v"))
            if s is None:
                missing.append({"metric": key, "why": entry.get("n") or "not measured"})
            else:
                scores.append((key, s, entry.get("v")))
        out[qid] = {
            "label": q["label"],
            "score": round(sum(s for _, s, _ in scores) / len(scores), 1) if scores else None,
            "drivers": [{"metric": k, "score": round(s, 1), "value": v,
                         "label": schema.CATALOGUE[k].label,
                         "unit": schema.CATALOGUE[k].unit} for k, s, v in scores],
            "missing": missing,
        }
    return out


def _bias(position: str | None) -> dict[str, float]:
    if not position:
        return {}
    p = position.lower()
    for key, bias in POSITION_BIAS.items():
        if key in p:
            return bias
    return {}


def _targets(profile: dict, qualities: list[str]) -> list[dict]:
    """Where each driver metric should be after the block.

    The target is the midpoint between where the player is and the 90th
    percentile anchor, capped at that anchor. That is deliberately modest: a
    twelve-week block that moves a metric halfway to elite is already an
    excellent block, and a target nobody hits makes the whole plan noise.
    """
    protocols = _knowledge("protocols.json")
    metrics = profile.get("metrics", {})
    out = []
    for qid in qualities:
        for key in protocols["qualities"][qid]["drivers"]:
            entry = metrics.get(key) or {}
            v = entry.get("v")
            metric = schema.CATALOGUE.get(key)
            if v is None or not metric or not metric.reference:
                continue
            low, mid, high = metric.reference
            target = v + (high - v) * 0.5
            # Do not set a target that is already behind the player.
            if (high >= low and target < v) or (high < low and target > v):
                continue
            out.append({
                "quality": qid, "metric": key, "label": metric.label,
                "unit": metric.unit,
                "current_value": round(float(v), 3),
                "target_value": round(float(target), 3),
                "reference_high": high,
                "change_pct": round(100.0 * (target - v) / abs(v), 1) if v else None,
            })
    return out


def plan_for(profile: dict, *, horizon_weeks: int = 12, max_qualities: int = 3,
             include_blocked: bool = True) -> dict:
    protocols = _knowledge("protocols.json")
    lab = {e["id"]: e for e in _knowledge("hpx_lab.json")["equipment"]}
    owned = _owned()

    scores = quality_scores(profile)
    bias = _bias(profile.get("position"))
    ranked = []
    for qid, q in scores.items():
        if q["score"] is None:
            continue
        need = (100.0 - q["score"]) * bias.get(qid, 1.0)
        ranked.append((need, qid, q["score"]))
    ranked.sort(reverse=True)
    chosen = [qid for _, qid, _ in ranked[:max_qualities]]
    # Readiness monitoring is not optional, whatever the deficits are.
    if "symmetry" not in chosen:
        chosen.append("symmetry")

    selected, blocked = [], []
    for proto in protocols["protocols"]:
        if proto["quality"] not in chosen:
            continue
        need = [e for e in proto["equipment_required"] if not owned.get(e)]
        entry = {
            "id": proto["id"], "name": proto["name"], "quality": proto["quality"],
            "quality_label": protocols["qualities"][proto["quality"]]["label"],
            "why": proto["why"], "dose": proto["dose"], "weekly": proto["weekly"],
            "block": proto["block"],
            "equipment": [{"id": e, "name": lab.get(e, {}).get("name", e),
                           "owned": owned.get(e, False),
                           "priority": lab.get(e, {}).get("priority")}
                          for e in proto["equipment_required"]],
            "equipment_optional": [{"id": e, "name": lab.get(e, {}).get("name", e),
                                    "owned": owned.get(e, False)}
                                   for e in proto.get("equipment_optional", [])],
            "confirm_with": proto["confirm_with"],
            "progression": proto["progression"],
            "contraindication": proto.get("contraindication"),
            "citation": proto["citation"],
            "days": DAY_PLAN.get(proto["quality"], ["MD-3"]),
            "blocked_by": need,
        }
        (blocked if need else selected).append(entry)

    week = _microcycle(selected)
    targets = _targets(profile, chosen)
    cost = _cost(selected, blocked if include_blocked else [], lab)

    return {
        "player": profile["id"],
        "display": profile.get("display"),
        "position": profile.get("position"),
        "horizon_weeks": horizon_weeks,
        "confidence": profile.get("confidence"),
        "qualities": scores,
        "priorities": [{"quality": qid, "label": scores[qid]["label"],
                        "score": scores[qid]["score"],
                        "need": round(need, 1),
                        "bias": bias.get(qid, 1.0)}
                       for need, qid, _ in ranked[:max_qualities]],
        "protocols": selected,
        "blocked": blocked if include_blocked else [],
        "week": week,
        "targets": targets,
        "cost": cost,
        "monitoring": sorted({c for p in selected for c in p["confirm_with"]}),
        "caveat": _caveat(profile, scores),
    }


def _microcycle(selected: list[dict]) -> list[dict]:
    """Place each protocol into the week, respecting its stated frequency."""
    week = {d: [] for d in DAYS}
    for proto in selected:
        slots = proto["days"] or ["MD-3"]
        for i in range(proto["weekly"]):
            day = slots[i % len(slots)]
            if proto["id"] not in [p["id"] for p in week[day]]:
                week[day].append({"id": proto["id"], "name": proto["name"],
                                  "quality": proto["quality"], "dose": proto["dose"]})
            else:
                alt = slots[(i + 1) % len(slots)]
                week[alt].append({"id": proto["id"], "name": proto["name"],
                                  "quality": proto["quality"], "dose": proto["dose"]})
    labels = {
        "MD+1": "recovery and monitoring", "MD+2": "off or aerobic",
        "MD-4": "highest load", "MD-3": "speed and cutting",
        "MD-2": "short, sharp, reactive", "MD-1": "primer", "MD": "match",
    }
    return [{"day": d, "focus": labels[d], "items": week[d]} for d in DAYS]


def _cost(selected: list[dict], blocked: list[dict], lab: dict) -> dict:
    used = {e["id"] for p in selected for e in p["equipment"]}
    needed = {e for p in blocked for e in p["blocked_by"]}
    have = s08_finance.lab_cost(required=sorted(used))
    unlock = s08_finance.lab_cost(required=sorted(needed)) if needed else None
    squad = s08_finance.DEFAULTS["squad_size"]
    # Reported in EUR alongside USD because the valuation model is in EUR; the
    # rate is an assumption like every other number in the finance stage.
    usd_eur = 0.92
    return {
        "equipment_in_use": sorted(used),
        "equipment_to_unlock": sorted(needed),
        "annualised_usd": have["annualised_usd"],
        "annual_per_player_eur": round(have["annualised_usd"] * usd_eur / squad),
        "unlock_capex_usd": unlock["capex_usd"] if unlock else 0,
        "unlock_annualised_usd": unlock["annualised_usd"] if unlock else 0,
        "usd_eur": usd_eur,
        "squad_size": squad,
        "note": ("lab cost is shared across the squad; import duty and VAT of roughly "
                 "20-30 percent are not included, per the equipment menu"),
    }


def _caveat(profile: dict, scores: dict) -> list[str]:
    out = []
    conf = profile.get("confidence", {})
    if conf.get("level") != "high":
        out.append(f"profile confidence is {conf.get('level')}: {conf.get('why')}")
    blind = [q["label"] for q in scores.values() if q["score"] is None]
    if blind:
        out.append("no measurable driver for: " + ", ".join(blind))
    partial = [f"{q['label']} ({len(q['missing'])} of "
               f"{len(q['missing']) + len(q['drivers'])} drivers missing)"
               for q in scores.values() if q["score"] is not None and q["missing"]]
    if partial:
        out.append("scored on partial evidence: " + ", ".join(partial))
    if not profile.get("mass_kg"):
        out.append("body mass was assumed at 78 kg; weigh the player and the "
                   "force-velocity targets change")
    out.append("all prescriptions here are a starting point for a coach, not a "
               "substitute for one")
    return out


def run(*, horizon_weeks: int = 12) -> dict:
    """Generate and store a plan for every profile."""
    plans = []
    for profile in store.list_players():
        plan = plan_for(profile, horizon_weeks=horizon_weeks)
        plan["uplift"] = s08_finance.uplift(profile, plan)
        plans.append(plan)
    store.write_json(store.STORE / "training.json",
                     {"n_plans": len(plans), "plans": plans})
    return {"n_plans": len(plans)}


def get(pid: str, *, horizon_weeks: int = 12) -> dict | None:
    profile = store.get_player(pid)
    if not profile:
        return None
    plan = plan_for(profile, horizon_weeks=horizon_weeks)
    plan["uplift"] = s08_finance.uplift(profile, plan)
    return plan
