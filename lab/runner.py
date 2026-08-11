"""Running stages, with progress that both the CLI and the web UI can watch.

Jobs run on a background thread and report into a small in-memory registry. A
two-hour match takes hours to process; nobody should be holding a terminal open
to find out how it went.
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from typing import Any, Callable

from . import store
from .stages import GLOBAL, PER_MATCH

STAGE_FN: dict[str, Any] = {name: mod for name, mod, _ in PER_MATCH + GLOBAL}
STAGE_ORDER = [name for name, _, _ in PER_MATCH]
GLOBAL_ORDER = [name for name, _, _ in GLOBAL]

_JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


def jobs() -> list[dict]:
    with _LOCK:
        out = list(_JOBS.values())
    out.sort(key=lambda j: j["started"], reverse=True)
    return out[:40]


def job(jid: str) -> dict | None:
    with _LOCK:
        return _JOBS.get(jid)


def _new(label: str, steps: list[str]) -> dict:
    jid = uuid.uuid4().hex[:10]
    entry = {"id": jid, "label": label, "state": "running", "started": time.time(),
             "steps": [{"name": s, "state": "pending"} for s in steps],
             "step": None, "progress": None, "log": [], "error": None,
             "finished": None}
    with _LOCK:
        _JOBS[jid] = entry
    return entry


def _log(entry: dict, msg: str) -> None:
    entry["log"].append(f"{time.strftime('%H:%M:%S')} {msg}")
    del entry["log"][:-200]


def run_match(mid: str, *, stages: list[str] | None = None,
              limit_s: float | None = None, background: bool = True,
              **kwargs) -> dict:
    """Run the per-match chain. `stages` defaults to everything not yet done."""
    done = store.stage_status(mid)
    todo = stages or [s for s in STAGE_ORDER if not done.get(s)]
    todo = [s for s in STAGE_ORDER if s in todo]  # keep pipeline order
    match = store.get_stage(mid, "ingest") or {}
    entry = _new(f"{match.get('name', mid)}", todo)

    def work():
        try:
            for step in entry["steps"]:
                name = step["name"]
                entry["step"] = name
                step["state"] = "running"
                step["t0"] = time.time()
                _log(entry, f"{name}: start")

                def progress(done_n, total_n, _name=name):
                    entry["progress"] = {"stage": _name, "done": done_n, "total": total_n}

                res = _call(name, mid, limit_s=limit_s, on_progress=progress, **kwargs)
                step["state"] = "done"
                step["elapsed_s"] = round(time.time() - step["t0"], 1)
                step["summary"] = _summary(name, res)
                _log(entry, f"{name}: {step['summary']} in {step['elapsed_s']}s")
                entry["progress"] = None
            entry["state"] = "done"
        except Exception as exc:
            entry["state"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["trace"] = traceback.format_exc()[-2000:]
            for step in entry["steps"]:
                if step["state"] == "running":
                    step["state"] = "failed"
            _log(entry, f"failed: {entry['error']}")
        finally:
            entry["finished"] = time.time()

    if background:
        threading.Thread(target=work, daemon=True, name=f"klab-{mid}").start()
    else:
        work()
    return entry


def run_global(*, background: bool = True) -> dict:
    entry = _new("profiles, valuation, training", GLOBAL_ORDER)

    def work():
        try:
            for step in entry["steps"]:
                step["state"] = "running"
                entry["step"] = step["name"]
                t0 = time.time()
                res = STAGE_FN[step["name"]].run()
                step["state"] = "done"
                step["elapsed_s"] = round(time.time() - t0, 1)
                step["summary"] = _summary(step["name"], res)
                _log(entry, f"{step['name']}: {step['summary']}")
            entry["state"] = "done"
        except Exception as exc:
            entry["state"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["trace"] = traceback.format_exc()[-2000:]
            _log(entry, f"failed: {entry['error']}")
        finally:
            entry["finished"] = time.time()

    if background:
        threading.Thread(target=work, daemon=True, name="klab-global").start()
    else:
        work()
    return entry


def _call(name: str, mid: str, *, limit_s=None, on_progress=None, **kwargs):
    mod = STAGE_FN[name]
    if name == "ingest":
        ing = store.get_stage(mid, "ingest")
        if not ing:
            raise RuntimeError("ingest must be run by adding the file")
        return ing
    if name == "relevance":
        return mod.run(mid, limit_s=limit_s, on_progress=on_progress)
    if name == "segment":
        return mod.run(mid, limit_s=limit_s, on_progress=on_progress,
                       tier=kwargs.get("tier"),
                       width=kwargs.get("width") or 960)
    if name == "calibrate":
        return mod.run(mid, points=kwargs.get("points"))
    if name == "pose":
        return mod.run(mid, on_progress=on_progress,
                       max_windows=kwargs.get("max_windows", 400))
    if name == "identify":
        return mod.run(mid, roster=kwargs.get("roster"), on_progress=on_progress,
                       lookup_web=kwargs.get("lookup_web", True))
    if name == "metrics":
        return mod.run(mid, on_progress=on_progress)
    raise KeyError(name)


def _summary(name: str, res: Any) -> str:
    if not isinstance(res, dict):
        return "done"
    if name == "relevance":
        return (f"kept {res['kept_s'] / 60:.1f} min of {res['scanned_s'] / 60:.1f} "
                f"({res['kept_fraction'] * 100:.0f}%)")
    if name == "segment":
        return (f"{res['n_tracks']} player tracks, {res['n_ball_tracks']} ball, "
                f"{res['tier']} tier, {res['rate_x_realtime']}x realtime")
    if name == "calibrate":
        if res.get("method") == "survey":
            return f"survey, {res.get('holdout_error_m') or res.get('fit_error_m')} m held out"
        return f"stature scale, {res.get('rel_error', '?')} relative error"
    if name == "pose":
        return f"{res['n_poses']} skeletons over {res['n_windows']} effort windows"
    if name == "identify":
        named = sum(1 for p in res["people"] if p.get("name"))
        return (f"{len(res['people'])} people, {named} named, "
                f"number read on {res['number_read_rate'] * 100:.0f}% of tracks")
    if name == "metrics":
        return f"{res['n_people']} people measured"
    if name == "profiles":
        return (f"{res['n_profiles']} profiles ({res['n_unlinked']} unlinked), "
                f"{res['n_fragments_discarded']} short fragments discarded "
                f"({res['fragment_minutes_discarded']} min)")
    if name == "finance":
        return f"{res['n_priced']} priced, book EUR {res['book_eur']:,}"
    if name == "training":
        return f"{res['n_plans']} plans"
    return "done"
