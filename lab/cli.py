"""klab - the command line. Everything the UI does, without the UI."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from . import media, remote, runner, store
from .config import CFG, ROOT
from .stages import GLOBAL, PER_MATCH, s00_ingest, s08_finance, s09_training


def _print(rows: list[list[str]], head: list[str]) -> None:
    if not rows:
        print("(none)")
        return
    widths = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    line = "  ".join(h.ljust(w) for h, w in zip(head, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def cmd_add(args) -> int:
    added = s00_ingest.add_many([Path(p) for p in args.paths])
    for a in added:
        warn = f"   ! {'; '.join(a['warnings'])}" if a["warnings"] else ""
        print(f"{a['match_id']}  {a['name']}  {a['duration_s'] / 60:.1f} min  "
              f"{a['width']}x{a['height']} @ {a['fps']:.0f}{warn}")
    if not added:
        print("no video files found")
        return 1
    return 0


def cmd_ls(args) -> int:
    rows = []
    for m in store.list_matches():
        stages = "".join("*" if m["stages"].get(s) else "." for s, _, _ in PER_MATCH)
        rows.append([m["id"], (m["name"] or "")[:34], f"{(m['duration_s'] or 0) / 60:.0f}m",
                     f"{m['width']}x{m['height']}", stages])
    _print(rows, ["id", "name", "len", "size", "".join(s[0] for s, _, _ in PER_MATCH)])
    if rows:
        print("\nstages: " + "  ".join(f"{s[0]}={s}" for s, _, _ in PER_MATCH))
    return 0


def cmd_run(args) -> int:
    targets = ([m["id"] for m in store.list_matches()] if args.match == "all"
               else [args.match])
    if not targets:
        print("no matches; klab add <file-or-folder>")
        return 1
    for mid in targets:
        stages = args.stages.split(",") if args.stages else None
        entry = runner.run_match(mid, stages=stages, limit_s=args.limit,
                                 background=True, tier=args.tier, width=args.width)
        _follow(entry)
        if entry["state"] == "failed":
            print(f"\n{entry['error']}", file=sys.stderr)
            if args.trace:
                print(entry.get("trace", ""), file=sys.stderr)
            return 1
    if not args.no_global:
        entry = runner.run_global(background=True)
        _follow(entry)
    return 0


def _follow(entry: dict) -> None:
    seen, last = 0, None
    tty = sys.stdout.isatty()
    while entry["state"] == "running":
        while seen < len(entry["log"]):
            if last is not None:
                print("\r" + " " * 60 + "\r", end="")
                last = None
            print(entry["log"][seen])
            seen += 1
        p = entry.get("progress")
        if tty and p and p.get("total"):
            line = (f"  {p['stage']}: {p['done']}/{p['total']} "
                    f"({100.0 * p['done'] / max(1, p['total']):.0f}%)")
            if line != last:
                print("\r" + line.ljust(58), end="", flush=True)
                last = line
        time.sleep(1.0)
    if last is not None:
        print("\r" + " " * 60 + "\r", end="")
    while seen < len(entry["log"]):
        print(entry["log"][seen])
        seen += 1


def cmd_profiles(args) -> int:
    if args.rebuild:
        print(runner.STAGE_FN["profiles"].run())
    rows = []
    for p in sorted(store.list_players(), key=lambda p: -(p["observed_minutes"] or 0)):
        v = p["metrics"].get("v_max", {}).get("v")
        rows.append([p["id"][:26], (p["display"] or "")[:26], p.get("team") or "-",
                     p.get("number") if p.get("number") is not None else "-",
                     f"{p['observed_minutes']:.1f}",
                     f"{v:.2f}" if v else "-",
                     p["confidence"]["level"]])
    _print(rows, ["id", "display", "team", "no", "min", "v_max", "conf"])
    return 0


def cmd_finance(args) -> int:
    res = s08_finance.run()
    print(f"book EUR {res['book_eur']:,} over {res['n_priced']} priced players "
          f"of {res['n_players']}")
    rows = [[r["display"][:28], f"{r['value_eur']:,}", str(r["index"]["index"]),
             str(r["risk"]["risk"]), r.get("confidence") or "-"]
            for r in res["players"][:args.top]]
    _print(rows, ["player", "value EUR", "index", "risk", "conf"])
    for u in res["unpriced"]:
        print(f"  unpriced: {u['display']} - {u['why']}")
    lab = res["lab_capex"]
    print(f"\nlab equipment in the catalogue: {lab['n_items']} items, "
          f"USD {lab['capex_usd']:,} capex + {lab['subscription_usd_pa']:,}/yr "
          f"subscription ({lab['import_and_vat_note']})")
    return 0


def cmd_training(args) -> int:
    if args.player:
        plan = s09_training.get(args.player, horizon_weeks=args.weeks)
        if not plan:
            print(f"no profile {args.player}")
            return 1
        _show_plan(plan)
        return 0
    res = s09_training.run(horizon_weeks=args.weeks)
    print(f"{res['n_plans']} plans written to store/training.json")
    return 0


def _show_plan(plan: dict) -> None:
    print(f"\n{plan['display']}   {plan.get('position') or 'position unknown'}   "
          f"{plan['horizon_weeks']} weeks")
    print(f"confidence: {plan['confidence']['level']} - {plan['confidence']['why']}\n")
    print("priorities")
    for p in plan["priorities"]:
        print(f"  {p['label']:32s} score {p['score']:5.1f}   need {p['need']:5.1f}")
    print("\nweek")
    for day in plan["week"]:
        if not day["items"]:
            continue
        print(f"  {day['day']:5s} {day['focus']}")
        for item in day["items"]:
            print(f"        {item['name']}  -  {item['dose']}")
    if plan["blocked"]:
        print("\nblocked by equipment the lab does not have")
        for b in plan["blocked"]:
            names = ", ".join(e["name"] for e in b["equipment"] if not e["owned"])
            print(f"  {b['name']}  needs {names}")
    print("\ntargets")
    for t in plan["targets"][:12]:
        print(f"  {t['label']:34s} {t['current_value']:8.2f} -> "
              f"{t['target_value']:8.2f} {t['unit']}")
    up = plan.get("uplift") or {}
    if up.get("uplift_eur") is not None:
        print(f"\nmodelled value {up['value_before_eur']:,} -> {up['value_after_eur']:,} EUR"
              f"   program {up['program_cost_eur']:,} EUR   ROI {up['roi']}")
    print("\ncaveats")
    for c in plan["caveat"]:
        print(f"  - {c}")


def cmd_gpu(args) -> int:
    if args.action == "status":
        st = remote.gpu_status()
        print(json.dumps(st, indent=1))
        w = remote.worker_alive()
        print("worker: " + (json.dumps(w["available"]) if w else "not running"))
        return 0 if st.get("reachable") else 1
    if args.action == "serve":
        stale = remote.shutdown_if_stale()
        if stale:
            print(f"retired a worker running older code ({stale})")
        stopped = remote.stop_remote_worker()
        if stopped:
            print(f"stopped process(es) still holding port {remote.PORT} "
                  f"on the box: {', '.join(stopped)}")
        remote.push_worker()
        argv = remote.serve_argv()
        print("holding: " + " ".join(argv[-2:]))
        print(f"worker will be on http://127.0.0.1:{remote.PORT} - ctrl-c to stop")
        return subprocess.call(argv)
    if args.action == "install":
        lines = (ROOT / "remote" / "requirements.txt").read_text().splitlines()
        pkgs = " ".join(f'"{line.strip()}"' for line in lines
                        if line.strip() and not line.lstrip().startswith("#"))
        cmd = f'"{CFG.remote.python}" -m pip install --user {pkgs}'
        print(f"$ {cmd}")
        res = subprocess.run(remote.CFG.remote.ssh_argv(cmd), text=True,
                             capture_output=True, timeout=3600)
        print(res.stdout[-3000:] or res.stderr[-3000:])
        return res.returncode
    if args.action == "health":
        w = remote.worker_alive(timeout=10)
        print(json.dumps(w, indent=1) if w else "no worker running")
        return 0 if w else 1
    return 1


def cmd_doctor(args) -> int:
    ok = True
    print(f"root          {ROOT}")
    print(f"ffmpeg        {CFG.ffmpeg}  {'ok' if media.have_ffmpeg() else 'MISSING'}")
    ok &= media.have_ffmpeg()
    for name in ("numpy", "scipy", "torch", "torchvision"):
        try:
            mod = __import__(name)
            print(f"{name:14s}{getattr(mod, '__version__', '?')}")
        except ImportError:
            print(f"{name:14s}MISSING" + ("  (needed for the local detector tier)"
                                          if name.startswith("torch") else ""))
            ok &= name in ("torch", "torchvision")
    st = remote.gpu_status()
    if st.get("reachable"):
        print(f"gpu           {st.get('gpu')}  {st.get('vram_free_mb', 0) / 1024:.0f} GB free")
        if st.get("commit_free_gb") is not None:
            print(f"commit        {st['commit_free_gb']} GB free of "
                  f"{st['commit_limit_gb']} GB  <- the real ceiling on Windows")
    else:
        print(f"gpu           unreachable: {st.get('error', 'no route')}")
    w = remote.worker_alive()
    print("worker        " + ("up: " + ", ".join(k for k, v in w["available"].items() if v)
                              if w else "not running (klab gpu serve)"))
    print(f"matches       {len(store.list_matches())}")
    print(f"profiles      {len(store.list_players())}")
    print(f"offline mode  {CFG.offline}")
    return 0 if ok else 1


def cmd_serve(args) -> int:
    from . import server
    server.serve(host=args.host, port=args.port, open_browser=not args.no_open)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="klab", description="KINESIS performance lab")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("add", help="register match videos")
    p.add_argument("paths", nargs="+")
    p.set_defaults(fn=cmd_add)

    p = sub.add_parser("ls", help="list matches and stage state")
    p.set_defaults(fn=cmd_ls)

    p = sub.add_parser("run", help="run the pipeline")
    p.add_argument("match", help="match id, or 'all'")
    p.add_argument("--stages", help="comma separated subset, default: what is missing")
    p.add_argument("--limit", type=float, help="only process this many seconds")
    p.add_argument("--tier", choices=["sam", "detect"], help="segmentation tier")
    p.add_argument("--width", type=int, default=960,
                   help="analysis width in px; raise it for a wide panorama, "
                        "where a downscale to 960 leaves players under 20 px")
    p.add_argument("--no-global", action="store_true", help="skip profiles/finance/training")
    p.add_argument("--trace", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("profiles", help="list player profiles")
    p.add_argument("--rebuild", action="store_true")
    p.set_defaults(fn=cmd_profiles)

    p = sub.add_parser("finance", help="price the book")
    p.add_argument("--top", type=int, default=20)
    p.set_defaults(fn=cmd_finance)

    p = sub.add_parser("training", help="generate regimes")
    p.add_argument("player", nargs="?", help="profile id; omit to write all")
    p.add_argument("--weeks", type=int, default=12)
    p.set_defaults(fn=cmd_training)

    p = sub.add_parser("gpu", help="the RTX box")
    p.add_argument("action", choices=["status", "serve", "install", "health"])
    p.set_defaults(fn=cmd_gpu)

    p = sub.add_parser("doctor", help="what is and is not working")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("serve", help="the operator UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8330)
    p.add_argument("--no-open", action="store_true")
    p.set_defaults(fn=cmd_serve)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
