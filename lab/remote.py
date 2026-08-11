"""Client for the RTX PRO 6000 box over Tailscale.

The box is Windows, non-admin, with no WSL, so there is no vLLM and no docker.
What it does have is a portable CPython with torch+cu128 and 96 GB of Blackwell.
So we ship `remote/worker.py` to it and hold a long-lived SSH session that runs
the worker as a small HTTP server on the box's loopback, forwarded to ours.

Held session, not fire-and-forget: Windows OpenSSH kills child processes when
the connection drops, and schtasks will not fire without an interactive logon.
A resident server is also the only way to load a 30B model once instead of once
per call.
"""
from __future__ import annotations

import base64
import json
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import CFG, ROOT

PORT = 8077
BASE = f"http://127.0.0.1:{PORT}"
WORKER_SRC = ROOT / "remote"


class RemoteError(RuntimeError):
    pass


class RemoteUnavailable(RemoteError):
    """The GPU is not reachable. Callers decide whether to fall back."""


# ------------------------------------------------------------------ plumbing

def _ssh(command: str, timeout: int = 60) -> subprocess.CompletedProcess:
    argv = CFG.remote.ssh_argv(command)
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                          errors="replace")


def reachable() -> bool:
    if not CFG.remote.enabled:
        return False
    try:
        return _ssh("echo ok", timeout=25).stdout.strip().endswith("ok")
    except (subprocess.TimeoutExpired, OSError):
        return False


def gpu_status() -> dict:
    """What the card and, more importantly, the commit charge look like.

    Under WDDM every CUDA byte is backed one-to-one by Windows commit, so free
    VRAM is not the ceiling - available pagefile is. A 4-bit 30B model wants
    about 20 GB of headroom; check for it before promising a run.
    """
    out: dict[str, Any] = {"reachable": False}
    try:
        res = _ssh("nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free "
                   "--format=csv,noheader,nounits", timeout=30)
    except (subprocess.TimeoutExpired, OSError) as exc:
        out["error"] = str(exc)
        return out
    if res.returncode != 0:
        out["error"] = (res.stderr or res.stdout).strip()[:300]
        return out
    out["reachable"] = True
    line = res.stdout.strip().splitlines()[0] if res.stdout.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) >= 4:
        out.update({
            "gpu": parts[0],
            "vram_total_mb": int(float(parts[1])),
            "vram_used_mb": int(float(parts[2])),
            "vram_free_mb": int(float(parts[3])),
        })
    ps = ("powershell -NoProfile -Command "
          "\"$o=Get-Counter '\\Memory\\Committed Bytes','\\Memory\\Commit Limit' "
          "-ErrorAction SilentlyContinue; "
          "if($o){$o.CounterSamples | ForEach-Object { $_.CookedValue }}\"")
    try:
        res = _ssh(ps, timeout=45)
        vals = [float(v) for v in res.stdout.split() if v.replace(".", "", 1).isdigit()]
        if len(vals) >= 2:
            committed, limit = vals[0], vals[1]
            out["commit_used_gb"] = round(committed / 2**30, 1)
            out["commit_limit_gb"] = round(limit / 2**30, 1)
            out["commit_free_gb"] = round((limit - committed) / 2**30, 1)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        pass
    return out


def _mkdir(path: str) -> None:
    """`mkdir` on cmd fails loudly if the directory exists; that is fine."""
    _ssh(f"mkdir {path}", timeout=40)


def _scp(sources: list[Path], dest: str, timeout: int) -> None:
    argv = ["scp", "-i", CFG.remote.key, "-o", "IdentitiesOnly=yes", "-q"]
    argv += [str(s) for s in sources]
    argv += [f"{CFG.remote.target}:{dest}"]
    res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RemoteError(f"upload failed: {res.stderr.strip()[:300]}")


def push_worker() -> str:
    """Copy remote/*.py to the box. Cheap; do it on every serve."""
    wd = CFG.remote.workdir
    _mkdir(wd)
    files = sorted(WORKER_SRC.glob("*.py"))
    if not files:
        raise RemoteError(f"no worker sources in {WORKER_SRC}")
    _scp(files, f"{wd}/", timeout=180)
    return wd


def push_file(local: Path, name: str | None = None) -> str:
    """Upload one file (a cut video, usually) and return its remote path.

    Skips the copy when the box already holds a file of the same size, so
    re-running pose after segment does not re-send a 3 GB cut.
    """
    name = name or local.name
    wd = CFG.remote.workdir
    scp_dest = f"{wd}/in/{name}"          # relative to the SSH landing directory
    worker_path = f"in/{name}"            # relative to the worker's cwd, which is wd
    size = local.stat().st_size
    probe = _ssh(f'powershell -NoProfile -Command "(Get-Item -LiteralPath '
                 f"'{scp_dest}' -ErrorAction SilentlyContinue).Length\"", timeout=40)
    if probe.stdout.strip().isdigit() and int(probe.stdout.strip()) == size:
        return worker_path
    _mkdir(f"{wd}\\in")
    _scp([local], scp_dest, timeout=7200)
    return worker_path


def serve_command() -> str:
    return f'cd {CFG.remote.workdir} && "{CFG.remote.python}" worker.py --port {PORT}'


def serve_argv() -> list[str]:
    """The held SSH session, with the worker's port forwarded to our loopback.

    Held rather than detached: Windows OpenSSH kills child processes when the
    connection drops, and schtasks will not fire without an interactive logon.
    """
    return [
        "ssh", "-i", CFG.remote.key,
        "-o", "IdentitiesOnly=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=1000",
        "-o", "ExitOnForwardFailure=yes",
        "-L", f"{PORT}:127.0.0.1:{PORT}",
        CFG.remote.target,
        serve_command(),
    ]


# ------------------------------------------------------------------ requests

def _request(path: str, payload: dict | None = None, timeout: float = 60.0) -> dict:
    url = f"{BASE}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        # The worker answered, and its body says what actually broke. Reporting
        # this as "no worker" would send an operator to restart a process that
        # is running perfectly well.
        try:
            detail = json.loads(exc.read().decode())
        except Exception:
            detail = {}
        msg = detail.get("error") or f"HTTP {exc.code}"
        trace = detail.get("trace")
        raise RemoteError(f"worker failed on {path}: {msg}"
                          + (f"\n{trace}" if trace else "")) from exc
    except urllib.error.URLError as exc:
        raise RemoteUnavailable(
            f"no worker on {BASE} ({exc.reason}). Start one with `klab gpu serve`."
        ) from exc
    except TimeoutError as exc:
        raise RemoteError(f"worker timed out after {timeout:.0f}s on {path}") from exc
    if body.get("error"):
        raise RemoteError(f"worker: {body['error']}")
    return body


def worker_alive(timeout: float = 3.0) -> dict | None:
    try:
        return _request("/health", timeout=timeout)
    except RemoteError:
        return None


def local_worker_version() -> str:
    import hashlib
    src = WORKER_SRC / "worker.py"
    return hashlib.sha256(src.read_bytes()).hexdigest()[:12] if src.exists() else "?"


def stop_remote_worker() -> list[str]:
    """Stop whatever holds the worker port on the box, over SSH.

    This cannot go through the tunnel: when `klab gpu serve` starts there is no
    tunnel yet, so a survivor from a previous session is invisible locally and
    perfectly alive remotely. It keeps the port, the new worker fails to bind,
    and the tunnel then forwards every request to the old code.

    `netstat -ano` to find the owner and `Stop-Process` to end it - `taskkill`
    answers "Acceso denegado" for this non-admin account even on its own
    processes.
    """
    res = _ssh(f'netstat -ano | findstr LISTENING | findstr :{PORT}', timeout=40)
    pids = {line.split()[-1] for line in res.stdout.splitlines()
            if line.strip().split()[-1].isdigit()}
    stopped = []
    for pid in pids:
        _ssh(f'powershell -NoProfile -Command "Stop-Process -Id {pid} -Force '
             f'-ErrorAction SilentlyContinue"', timeout=40)
        stopped.append(pid)
    return stopped


def shutdown_if_stale() -> str | None:
    """Retire a worker running an older copy of worker.py.

    Windows OpenSSH is supposed to kill the child when the session drops, and
    usually does; when it does not, the survivor keeps port 8077 and the new
    worker silently fails to bind. Every subsequent call then hits the old code
    and fails with `unknown job kind`, which looks like a client bug and is not.
    """
    alive = worker_alive()
    if not alive:
        return None
    running = alive.get("code_version")
    if running == local_worker_version():
        return None
    try:
        _request("/shutdown", {}, timeout=10)
    except RemoteError:
        pass  # a worker old enough to lack /shutdown; fall through to the kill
    for _ in range(15):
        if worker_alive(timeout=2.0) is None:
            return running or "unknown"
        time.sleep(1.0)
    pid = alive.get("pid")
    if pid:
        # `taskkill` answers "Acceso denegado" for this non-admin account even on
        # its own processes; PowerShell's Stop-Process does not.
        _ssh(f'powershell -NoProfile -Command "Stop-Process -Id {pid} -Force '
             f'-ErrorAction SilentlyContinue"', timeout=40)
        for _ in range(10):
            if worker_alive(timeout=2.0) is None:
                break
            time.sleep(1.0)
    return running or "unknown"


def job(kind: str, payload: dict, timeout: float = 3600.0) -> dict:
    """Run one job on the box and return its result."""
    body = dict(payload)
    body["kind"] = kind
    return _request("/job", body, timeout=timeout)


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


# -------------------------------------------------------------- held session

def warmup(kind: str = "vlm", *, model: str | None = None,
           timeout: float = 5400.0) -> dict:
    """Load a model before the work starts.

    Deliberately separate from the jobs that use it. A first classification that
    silently triggers a sixty-gigabyte download will exceed its own timeout,
    die holding the Hugging Face cache lock, and then block every retry with a
    stall that looks like a network problem and is not.
    """
    payload: dict[str, Any] = {"model_kind": kind}
    if model:
        payload["model"] = model
    return job("load", payload, timeout=timeout)


def cached(model: str | None = None) -> dict:
    """Whether the box already holds these weights."""
    return job("cached", {"model": model} if model else {}, timeout=60)


class Session:
    """Context manager that keeps the worker up for the length of a pipeline
    run, and leaves an already-running one alone.

    Pass warm="vlm" to guarantee the model is resident before the first job.
    """

    def __init__(self, *, autostart: bool = True, boot_timeout: float = 240.0,
                 warm: str | None = None, model: str | None = None):
        self.autostart = autostart
        self.boot_timeout = boot_timeout
        self.warm = warm
        self.model = model
        self.proc: subprocess.Popen | None = None
        self.borrowed = False

    def _warm(self) -> "Session":
        if self.warm:
            warmup(self.warm, model=self.model)
        return self

    def __enter__(self) -> "Session":
        if worker_alive():
            self.borrowed = True
            return self._warm()
        if not self.autostart:
            raise RemoteUnavailable("no worker running; start `klab gpu serve`")
        shutdown_if_stale()
        push_worker()
        self.proc = subprocess.Popen(serve_argv(), stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        deadline = time.time() + self.boot_timeout
        while time.time() < deadline:
            if worker_alive():
                return self._warm()
            if self.proc.poll() is not None:
                raise RemoteUnavailable(
                    "the SSH session to the GPU box exited before the worker came up"
                )
            time.sleep(2.0)
        self.__exit__(None, None, None)
        raise RemoteUnavailable(f"worker did not come up within {self.boot_timeout:.0f}s")

    def __exit__(self, *exc) -> None:
        if self.proc is not None and not self.borrowed:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def describe() -> str:
    r = CFG.remote
    return (f"{r.target}  python={r.python}  workdir={r.workdir}\n"
            f"  serve: {shlex.join(serve_argv())}")
