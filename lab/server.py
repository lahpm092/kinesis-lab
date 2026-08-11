"""The operator UI's back end. Stdlib only, on purpose.

This is a tool a performance lab runs on one machine on their own network. It
does not need a build step, a framework or a package manager to start.
"""
from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import media, remote, runner, schema, store
from .config import CFG, MEDIA, ROOT, VIDEOS
from .stages import GLOBAL, PER_MATCH, s00_ingest, s03_calibrate, s08_finance, s09_training

WEB = ROOT / "web"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "klab"

    def log_message(self, fmt, *args):
        if "/api/" in str(args[0]) and "state" not in str(args[0]):
            print(f"  {args[0]}")

    # ------------------------------------------------------------- plumbing
    def _json(self, payload, code: int = 200) -> None:
        body = json.dumps(payload, default=str).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, cache: bool = False) -> None:
        if not path.exists() or not path.is_file():
            self._json({"error": "not found"}, 404)
            return
        data = path.read_bytes()
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        self.send_header("cache-control", "max-age=86400" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("content-length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        url = urlparse(self.path)
        route = url.path.rstrip("/") or "/"
        q = parse_qs(url.query)
        try:
            if route == "/":
                self._file(WEB / "index.html")
            elif route in ("/app.js", "/style.css"):
                self._file(WEB / route.lstrip("/"))
            elif route.startswith("/media/"):
                rel = unquote(route[len("/media/"):])
                target = (MEDIA / rel).resolve()
                if MEDIA.resolve() in target.parents:
                    self._file(target, cache=True)
                else:
                    self._json({"error": "forbidden"}, 403)
            elif route == "/api/state":
                self._json(self._state())
            elif route == "/api/jobs":
                self._json({"jobs": runner.jobs()})
            elif route == "/api/catalogue":
                self._json({"metrics": schema.catalogue_json(),
                            "groups": schema.GROUP_LABELS,
                            "provenance": schema.PROVENANCE_MEANING})
            elif route == "/api/browse":
                self._json(self._browse(q.get("path", [str(VIDEOS)])[0]))
            elif route.startswith("/api/match/"):
                self._json(self._match(route.split("/")[-1]))
            elif route.startswith("/api/player/"):
                pid = route.split("/")[-1]
                p = store.get_player(pid)
                self._json(p or {"error": "no such profile"}, 200 if p else 404)
            elif route.startswith("/api/training/"):
                pid = route.split("/")[-1]
                weeks = int(q.get("weeks", [12])[0])
                plan = s09_training.get(pid, horizon_weeks=weeks)
                self._json(plan or {"error": "no such profile"}, 200 if plan else 404)
            elif route == "/api/finance":
                self._json(store.read_json(store.STORE / "valuation.json") or s08_finance.run())
            elif route == "/api/equipment":
                self._json(s08_finance.lab_cost())
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:  # a lab tool should say what broke
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    # ----------------------------------------------------------------- POST
    def do_POST(self):
        route = urlparse(self.path).path.rstrip("/")
        try:
            body = self._body()
            if route == "/api/add":
                added = s00_ingest.add_many([Path(p) for p in body.get("paths", [])])
                self._json({"added": added})
            elif route == "/api/run":
                entry = runner.run_match(
                    body["match"], stages=body.get("stages"),
                    limit_s=body.get("limit_s"), tier=body.get("tier"),
                    roster=body.get("roster"), points=body.get("points"))
                self._json(entry)
            elif route == "/api/global":
                self._json(runner.run_global())
            elif route == "/api/calibrate":
                self._json(s03_calibrate.run(body["match"], points=body.get("points")))
            elif route == "/api/settings":
                current = store.settings()
                current.update(body)
                store.put_settings(current)
                self._json(current)
            elif route == "/api/finance":
                self._json(s08_finance.run(assumptions=body.get("assumptions")))
            elif route == "/api/forget":
                self._json({"dropped": store.drop_match(body["match"])})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    # ------------------------------------------------------------- payloads
    def _state(self) -> dict:
        w = remote.worker_alive(timeout=1.0)
        return {
            "matches": store.list_matches(),
            "players": [{"id": p["id"], "display": p["display"], "team": p.get("team"),
                         "number": p.get("number"), "photo": p.get("photo"),
                         "position": p.get("position"), "age": p.get("age"),
                         "minutes": p["observed_minutes"],
                         "identified": p.get("identified"),
                         "confidence": p["confidence"]["level"],
                         "v_max": (p["metrics"].get("v_max") or {}).get("v")}
                        for p in sorted(store.list_players(),
                                        key=lambda p: -(p["observed_minutes"] or 0))],
            "jobs": runner.jobs(),
            "stages": [{"name": n, "what": w2} for n, _, w2 in PER_MATCH],
            "global_stages": [{"name": n, "what": w2} for n, _, w2 in GLOBAL],
            "gpu": {"worker": bool(w),
                    "available": (w or {}).get("available"),
                    "memory": (w or {}).get("memory"),
                    "models": CFG.models.__dict__},
            "settings": store.settings(),
            "video_dir": str(VIDEOS),
            "offline": CFG.offline,
        }

    def _match(self, mid: str) -> dict:
        out = {"id": mid, "stages": {}}
        for name, _, _ in PER_MATCH:
            data = store.get_stage(mid, name)
            if not data:
                continue
            # Trim the two artifacts that are large by nature.
            if name == "relevance":
                data = {**data, "decisions": data["decisions"][:400]}
            if name == "pose":
                data = {**data, "poses": [], "n_poses": data.get("n_poses")}
            if name == "segment":
                data = {**data, "tracks": [{k: v for k, v in t.items()
                                            if k in ("id", "cls", "seg")} |
                                           {"n": len(t["t"]),
                                            "t0": t["t"][0], "t1": t["t"][-1]}
                                           for t in data["tracks"]],
                        "ball": []}
            out["stages"][name] = data
        return out

    def _browse(self, path: str) -> dict:
        p = Path(path).expanduser()
        if not p.exists():
            p = VIDEOS
        if p.is_file():
            p = p.parent
        entries = []
        for child in sorted(p.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower())):
            if child.name.startswith("."):
                continue
            is_video = child.suffix.lower() in media.VIDEO_SUFFIXES
            if child.is_dir() or is_video:
                entries.append({"name": child.name, "path": str(child),
                                "dir": child.is_dir(),
                                "size_mb": round(child.stat().st_size / 2**20, 1)
                                if child.is_file() else None})
        return {"path": str(p), "parent": str(p.parent), "entries": entries[:500]}


def serve(host: str = "127.0.0.1", port: int = 8330, open_browser: bool = True) -> None:
    url = f"http://{host}:{port}"
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"klab on {url}")
    print(f"  videos   {VIDEOS}")
    print(f"  store    {store.STORE}")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
