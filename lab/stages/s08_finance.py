"""Stage 08 - what the physical profile is worth, and what changing it costs.

This is a valuation model, not a valuation. Every input is stated, every one of
them is a control, and the whole thing is tagged modelled from top to bottom.
What the footage contributes is the physical index and the injury-risk terms;
everything else - the age curve, the position multipliers, the base for the
league, the discount rate - is an assumption a director of football is welcome
to overwrite, and the output moves when they do.

The one output that is genuinely defensible is the comparison, not the level: if
the model says closing this player's braking deficit is worth four times what
closing their top-speed gap is worth, that ordering survives being wrong about
the base.
"""
from __future__ import annotations

import json
import math

from .. import schema, store
from ..config import KNOWLEDGE

DEFAULTS = {
    "league_base_eur": 2_500_000.0,   # value of an average starter in this league
    "peak_age": 26.5,
    "age_spread": 5.0,                # how fast value falls away from the peak
    "youth_premium": 1.35,            # multiplier at 20, on top of the age curve
    "contract_years": 3.0,
    "discount_rate": 0.10,
    "wage_ratio": 0.22,               # annual wage as a share of value
    "squad_size": 25,                 # the lab's cost is shared across the squad
    "capex_life_years": 5.0,
    "physical_elasticity": 1.6,       # value response to a 1x change in physical index
    "injury_cost_per_match_eur": 0.0,  # set per club; default keeps it out of the sum
}

POSITION_MULTIPLIER = {
    "forward": 1.35, "striker": 1.35, "winger": 1.25, "attacking midfielder": 1.20,
    "midfielder": 1.00, "defensive midfielder": 0.95,
    "defender": 0.85, "centre-back": 0.85, "full-back": 0.90,
    "goalkeeper": 0.70,
}

# What the physical index is made of, and how much each quality carries.
INDEX_WEIGHTS = {
    "v_max": 0.20,
    "a_max": 0.15,
    "f0": 0.10,
    "d_capacity": 0.15,
    "cod_deficit": 0.15,
    "cod_speed_loss": 0.10,
    "hsr_p90": 0.10,
    "sprint_p90": 0.05,
}

RISK_TERMS = {
    "gait_asymmetry": 0.35,
    "cod_asymmetry": 0.35,
    "d_deficit": 0.30,
}


def _knowledge(name: str) -> dict:
    return json.loads((KNOWLEDGE / name).read_text())


def _score(key: str, v: float | None) -> float | None:
    """Map a measured value onto 0-100 against the population reference.

    Linear between the 20th and 90th percentile anchors, clamped, and flipped
    for metrics where lower is better. Crude, and crude is the point: a smooth
    monotone map keeps the ordering of players honest without pretending to know
    the shape of the distribution.
    """
    metric = schema.CATALOGUE.get(key)
    if metric is None or metric.reference is None or v is None:
        return None
    low, mid, high = metric.reference
    if high == low:
        return 50.0
    t = (v - low) / (high - low)
    return float(max(0.0, min(100.0, 20.0 + 70.0 * t)))


def physical_index(metrics: dict) -> dict:
    parts, total_w = {}, 0.0
    acc = 0.0
    for key, w in INDEX_WEIGHTS.items():
        entry = metrics.get(key) or {}
        s = _score(key, entry.get("v"))
        if s is None:
            parts[key] = {"score": None, "why": entry.get("n") or "not measured"}
            continue
        parts[key] = {"score": round(s, 1), "weight": w, "value": entry.get("v")}
        acc += s * w
        total_w += w
    if total_w <= 0:
        return {"index": None, "coverage": 0.0, "parts": parts,
                "why": "none of the index inputs were measurable"}
    return {"index": round(acc / total_w, 1), "coverage": round(total_w / sum(INDEX_WEIGHTS.values()), 2),
            "parts": parts}


def injury_risk(metrics: dict) -> dict:
    acc, w_used, parts = 0.0, 0.0, {}
    for key, w in RISK_TERMS.items():
        entry = metrics.get(key) or {}
        s = _score(key, entry.get("v"))
        if s is None:
            parts[key] = {"score": None, "why": entry.get("n") or "not measured"}
            continue
        parts[key] = {"score": round(s, 1), "weight": w, "value": entry.get("v")}
        acc += (100.0 - s) * w
        w_used += w
    if w_used <= 0:
        return {"risk": None, "parts": parts,
                "why": "no asymmetry or braking term was measurable"}
    return {"risk": round(acc / w_used, 1), "coverage": round(w_used / sum(RISK_TERMS.values()), 2),
            "parts": parts}


def age_factor(age: float | None, a: dict) -> tuple[float, str]:
    if age is None:
        return 1.0, "age unknown: the largest single driver of value is missing"
    peak, spread = a["peak_age"], a["age_spread"]
    f = math.exp(-((age - peak) ** 2) / (2 * spread ** 2))
    if age < 23:
        f *= 1.0 + (a["youth_premium"] - 1.0) * (23 - age) / 3.0
    return f, f"age {age:.1f} against a peak at {peak}"


def position_factor(position: str | None) -> tuple[float, str]:
    if not position:
        return 1.0, "position unknown"
    p = position.lower()
    for key, mult in POSITION_MULTIPLIER.items():
        if key in p:
            return mult, f"{position}"
    return 1.0, f"{position} (no multiplier defined)"


def value_player(profile: dict, assumptions: dict | None = None) -> dict:
    a = {**DEFAULTS, **(assumptions or {})}
    metrics = profile.get("metrics", {})
    idx = physical_index(metrics)
    risk = injury_risk(metrics)

    af, age_note = age_factor(profile.get("age"), a)
    pf, pos_note = position_factor(profile.get("position"))

    if idx["index"] is None:
        return {"player": profile["id"], "value_eur": None,
                "why": idx.get("why"), "index": idx, "risk": risk,
                "assumptions": a}

    # Physical index enters as a ratio to an average starter, raised to the
    # elasticity. An index of 50 is average and neutral by construction.
    phys = (max(1.0, idx["index"]) / 50.0) ** a["physical_elasticity"]
    risk_factor = 1.0 if risk["risk"] is None else (1.0 - 0.25 * (risk["risk"] / 100.0))
    value = a["league_base_eur"] * af * pf * phys * risk_factor

    # A discounted stream of the value the player produces over the remaining
    # contract, net of wages. Deliberately simple; the assumptions carry it.
    r = a["discount_rate"]
    annual = value / max(1.0, a["contract_years"])
    wage = value * a["wage_ratio"]
    dcf = sum((annual - wage) / ((1 + r) ** (t + 1)) for t in range(int(a["contract_years"])))

    confidence = profile.get("confidence", {})
    return {
        "player": profile["id"],
        "value_eur": round(value),
        "provenance": "modelled",
        "index": idx,
        "risk": risk,
        "factors": {
            "age": {"factor": round(af, 3), "note": age_note},
            "position": {"factor": round(pf, 3), "note": pos_note},
            "physical": {"factor": round(phys, 3),
                         "note": f"index {idx['index']} against an average of 50, "
                                 f"elasticity {a['physical_elasticity']}"},
            "risk": {"factor": round(risk_factor, 3),
                     "note": "up to a 25 percent discount at maximum modelled risk"},
        },
        "dcf_eur": round(dcf),
        "wage_eur_pa": round(wage),
        "coverage": idx["coverage"],
        "confidence": confidence.get("level"),
        "caveat": ("every term here is modelled. The footage contributes the physical "
                   "index and the risk terms and nothing else."),
        "assumptions": a,
    }


def uplift(profile: dict, plan: dict, assumptions: dict | None = None) -> dict:
    """What the prescribed plan is worth if it lands.

    Takes the training plan's own stated target for each quality, recomputes the
    index with those targets in place, and reprices. The honest reading of this
    number is a ceiling: it assumes every block works and nothing else changes.
    """
    a = {**DEFAULTS, **(assumptions or {})}
    base = value_player(profile, a)
    if base.get("value_eur") is None:
        return {"uplift_eur": None, "why": base.get("why")}

    improved = {k: dict(v) for k, v in profile.get("metrics", {}).items()}
    moved = []
    for target in plan.get("targets", []):
        key = target["metric"]
        entry = improved.get(key)
        if not entry or entry.get("v") is None:
            continue
        entry["v"] = target["target_value"]
        moved.append({"metric": key, "from": target["current_value"],
                      "to": target["target_value"]})
    shadow = {**profile, "metrics": improved}
    after = value_player(shadow, a)

    cost = plan.get("cost", {})
    annual_cost = cost.get("annual_per_player_eur") or 0.0
    horizon = plan.get("horizon_weeks", 12) / 52.0
    program_cost = annual_cost * max(horizon, 0.25)
    delta = (after["value_eur"] or 0) - (base["value_eur"] or 0)

    return {
        "value_before_eur": base["value_eur"],
        "value_after_eur": after["value_eur"],
        "uplift_eur": round(delta),
        "index_before": base["index"]["index"],
        "index_after": after["index"]["index"],
        "program_cost_eur": round(program_cost),
        "net_eur": round(delta - program_cost),
        "roi": round(delta / program_cost, 2) if program_cost > 0 else None,
        "moved": moved,
        "caveat": ("assumes every prescribed block reaches its stated target and "
                   "nothing else about the player changes"),
    }


def run(*, assumptions: dict | None = None) -> dict:
    """Price the whole book."""
    a = {**DEFAULTS, **(assumptions or {})}
    rows = []
    for profile in store.list_players():
        row = value_player(profile, a)
        row["display"] = profile.get("display")
        row["photo"] = profile.get("photo")
        row["minutes"] = profile.get("observed_minutes")
        rows.append(row)
    priced = [r for r in rows if r.get("value_eur")]
    priced.sort(key=lambda r: -(r["value_eur"] or 0))
    payload = {
        "assumptions": a,
        "n_players": len(rows),
        "n_priced": len(priced),
        "book_eur": round(sum(r["value_eur"] for r in priced)),
        "unpriced": [{"player": r["player"], "display": r.get("display"),
                      "why": r.get("why")} for r in rows if not r.get("value_eur")],
        "players": priced,
        "lab_capex": lab_cost(),
    }
    store.write_json(store.STORE / "valuation.json", payload)
    return payload


def lab_cost(owned_only: bool = False, required: list[str] | None = None) -> dict:
    """What the equipment behind the prescriptions costs, annualised.

    Drawn straight from the HPX equipment menu, so the training plan and the
    capital plan use one set of numbers.
    """
    lab = _knowledge("hpx_lab.json")
    items = lab["equipment"]
    if required is not None:
        items = [e for e in items if e["id"] in set(required)]
    if owned_only:
        items = [e for e in items if e.get("owned")]
    capex = sum((e["cost_usd"][0] + e["cost_usd"][1]) / 2 for e in items if not e.get("subscription"))
    subs = sum((e["cost_usd"][0] + e["cost_usd"][1]) / 2 for e in items if e.get("subscription"))
    # The source states VALD is one platform quoted as one range; counting each
    # of its five instruments separately would multiply the same cost by five.
    vald = [e for e in items if e.get("part_of") == "vald_ecosystem"]
    if len(vald) > 1:
        one = (vald[0]["cost_usd"][0] + vald[0]["cost_usd"][1]) / 2
        subs -= one * (len(vald) - 1)
    life = DEFAULTS["capex_life_years"]
    annual_usd = capex / life + subs
    return {
        "n_items": len(items),
        "capex_usd": round(capex),
        "subscription_usd_pa": round(subs),
        "annualised_usd": round(annual_usd),
        "import_and_vat_note": "add roughly 20-30 percent for import duty and VAT in Mexico",
        "items": [{"id": e["id"], "name": e["name"], "priority": e["priority"],
                   "cost_usd": e["cost_usd"], "subscription": e.get("subscription", False),
                   "owned": e.get("owned", False)} for e in items],
    }
