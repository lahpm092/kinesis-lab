"""klab GPU worker - runs ON the RTX PRO 6000 box, driven over an SSH tunnel.

Stdlib HTTP on loopback. No framework, because this file is scp'd to a Windows
box with a portable CPython and has to start with whatever is already there.

Models are loaded on first use and stay resident: loading a 30B VLM per call
would cost more than the inference. Every capability degrades independently -
if SAM is missing you can still run the relevance filter.

  POST /health   -> what is loaded, what is available, memory, code version
  POST /job      -> {"kind": ..., ...}       one unit of work
  POST /unload   -> {"model": "vlm"|"sam"|"pose"|"all"}
  POST /shutdown -> exit, so a newer copy of this file can take the port

Run:  C:\\pytools\\tools\\python.exe worker.py --port 8077
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import io
import json
import os
import pathlib
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DEFAULT_VLM = "Qwen/Qwen3-VL-8B-Instruct"

_LOCK = threading.Lock()
_STATE = {"vlm": None, "sam": None, "pose": None}
_LOG: list[str] = []


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    _LOG.append(line)
    del _LOG[:-400]
    print(line, flush=True)


# --------------------------------------------------------------------- memory

def commit_status() -> dict:
    """Windows commit charge, which is the real ceiling under WDDM.

    nvidia-smi will happily report 90 GB free while a 2 GB allocation fails,
    because every CUDA byte is backed one-to-one by RAM plus pagefile.
    """
    if os.name != "nt":
        return {}
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return {}
    gb = float(1 << 30)
    return {
        "ram_total_gb": round(st.ullTotalPhys / gb, 1),
        "ram_free_gb": round(st.ullAvailPhys / gb, 1),
        "commit_limit_gb": round(st.ullTotalPageFile / gb, 1),
        "commit_free_gb": round(st.ullAvailPageFile / gb, 1),
    }


def vram_status() -> dict:
    try:
        import torch
        if not torch.cuda.is_available():
            return {"cuda": False}
        free, total = torch.cuda.mem_get_info()
        gb = float(1 << 30)
        return {"cuda": True, "gpu": torch.cuda.get_device_name(0),
                "vram_free_gb": round(free / gb, 1), "vram_total_gb": round(total / gb, 1)}
    except Exception as exc:
        return {"cuda": False, "error": str(exc)[:200]}


def have(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


# ------------------------------------------------------------------ decoding

def ffmpeg_exe() -> str:
    """A usable ffmpeg. The box has none on PATH and we cannot install one
    system-wide, so imageio-ffmpeg's bundled static binary is the supported
    route; it is a plain pip install and needs no admin."""
    exe = os.environ.get("KLAB_FFMPEG")
    if exe and os.path.exists(exe):
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def decode(path: str, fps: float, width: int = 960, start: float = 0.0,
           end: float | None = None):
    """Yield (t, HxWx3 uint8 RGB) from a video on this box."""
    import re
    import subprocess
    import numpy as np

    # imageio-ffmpeg ships ffmpeg but not ffprobe, so the source dimensions come
    # from ffmpeg's own stream banner on stderr.
    info = subprocess.run([ffmpeg_exe(), "-nostdin", "-hide_banner", "-i", path],
                          capture_output=True, text=True, errors="replace").stderr
    m = re.search(r",\s(\d{2,5})x(\d{2,5})[\s,]", info)
    if not m:
        raise RuntimeError(
            f"could not read dimensions of {path!r} from cwd {os.getcwd()!r}; "
            f"exists={os.path.exists(path)}. ffmpeg said: {info.strip()[-300:]}")
    sw, sh = int(m.group(1)), int(m.group(2))
    height = max(2, int(round(width * sh / sw)) // 2 * 2)

    argv = [ffmpeg_exe(), "-nostdin", "-v", "error"]
    if start:
        argv += ["-ss", f"{start:.3f}"]
    argv += ["-i", path]
    if end is not None:
        argv += ["-t", f"{max(0.0, end - start):.3f}"]
    argv += ["-vf", f"fps={fps},scale={width}:{height}", "-pix_fmt", "rgb24",
             "-f", "rawvideo", "-"]
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    nbytes = width * height * 3
    idx = 0
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if not buf or len(buf) < nbytes:
                break
            yield start + idx / fps, np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            idx += 1
    finally:
        proc.stdout.close()
        proc.wait(timeout=10)


# ----------------------------------------------------------------------- VLM

def load_vlm(model_id: str, load: str = "4bit"):
    """Qwen3-VL class model through transformers.

    4-bit by default. Not for VRAM - there are 96 GB of it - but because
    Windows commit charge caps cumulative CUDA allocation near the installed
    RAM plus pagefile, and a bf16 30B model plus its KV cache walks straight
    into that wall. See docs/MODELS.md.
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    kwargs = {"dtype": torch.bfloat16, "device_map": "cuda:0"}
    if load in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=(load == "4bit"),
            load_in_8bit=(load == "8bit"),
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    log(f"loading VLM {model_id} ({load})")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs).eval()
    log(f"VLM ready in {time.time() - t0:.0f}s")
    return {"model": model, "processor": processor, "id": model_id, "load": load}


def vlm_generate(images: list, prompt: str, max_new_tokens: int = 128) -> str:
    st = _STATE["vlm"]
    model, processor = st["model"], st["processor"]
    content = [{"type": "image", "image": im} for im in images]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
    import torch
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = out[0][inputs["input_ids"].shape[1]:]
    return processor.decode(trimmed, skip_special_tokens=True).strip()


def parse_json_reply(raw: str) -> dict:
    """Models wrap JSON in prose and fences often enough to be worth handling."""
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("```")[1] if "```" in s[3:] else s[3:]
        s = s[4:] if s.lower().startswith("json") else s
    a, b = s.find("{"), s.rfind("}")
    if a >= 0 and b > a:
        try:
            return json.loads(s[a:b + 1])
        except json.JSONDecodeError:
            pass
    return {"raw": raw[:400]}


# ----------------------------------------------------------------------- jobs

def job_vlm_classify(req: dict) -> dict:
    from PIL import Image
    with _LOCK:
        if _STATE["vlm"] is None:
            _STATE["vlm"] = load_vlm(
                req.get("model") or os.environ.get("KLAB_VLM", DEFAULT_VLM),
                req.get("load") or os.environ.get("KLAB_VLM_LOAD", "4bit"))
        img = Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))).convert("RGB")
        raw = vlm_generate([img], req["prompt"], int(req.get("max_new_tokens", 96)))
    out = parse_json_reply(raw)
    labels = req.get("labels")
    if labels and out.get("label") not in labels:
        low = str(out.get("label", "") or out.get("raw", "")).lower()
        out["label"] = next((l for l in labels if l in low), None)
    return out


def job_vlm_ask(req: dict) -> dict:
    """Free-form question over one or more images. Used for identification."""
    from PIL import Image
    imgs = [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")
            for b in req.get("images_b64", [])]
    with _LOCK:
        if _STATE["vlm"] is None:
            _STATE["vlm"] = load_vlm(
                req.get("model") or os.environ.get("KLAB_VLM", DEFAULT_VLM),
                req.get("load") or os.environ.get("KLAB_VLM_LOAD", "4bit"))
        raw = vlm_generate(imgs, req["prompt"], int(req.get("max_new_tokens", 256)))
    out = parse_json_reply(raw)
    out.setdefault("raw", raw[:600])
    return out


def load_sam(model_id: str, variant: str = "multiplex"):
    """SAM 3.1 video predictor. Concept prompts, joint multi-object tracking."""
    log(f"loading SAM {model_id} ({variant})")
    from sam3.build_sam import build_sam3_video_predictor  # type: ignore
    predictor = build_sam3_video_predictor(model_id=model_id, variant=variant)
    log("SAM ready")
    return {"predictor": predictor, "id": model_id, "variant": variant}


def job_sam_track(req: dict) -> dict:
    """Track every instance of the given concepts through a video on this box.

    Returns per-frame boxes and track ids. Masks are summarised to area and
    centroid unless `return_masks` is set, because a per-pixel mask for 22
    players over 55 minutes is gigabytes of JSON nobody reads.
    """
    import numpy as np
    path = req["video"]
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} (worker cwd is {os.getcwd()})")
    prompts = req.get("prompts") or ["soccer player", "soccer ball"]
    fps = float(req.get("fps", 12.5))
    width = int(req.get("width", 960))
    start = float(req.get("start", 0.0))
    end = req.get("end")

    with _LOCK:
        if _STATE["sam"] is None:
            _STATE["sam"] = load_sam(req.get("model") or os.environ.get(
                "KLAB_SAM", "facebook/sam3.1"), req.get("variant", "multiplex"))
        predictor = _STATE["sam"]["predictor"]
        frames = [f for _, f in decode(path, fps, width, start, end)]
        times = [start + i / fps for i in range(len(frames))]
        if not frames:
            raise RuntimeError("no frames decoded")
        out_frames: list[dict] = []
        state = predictor.init_state(video=np.stack(frames))
        for concept in prompts:
            predictor.add_concept(state, text=concept)
        for f_idx, obj_ids, boxes, masks in predictor.propagate_in_video(state):
            dets = []
            for k, oid in enumerate(obj_ids):
                x0, y0, x1, y1 = [float(v) for v in boxes[k]]
                det = {"id": int(oid), "box": [round(x0, 1), round(y0, 1),
                                               round(x1, 1), round(y1, 1)]}
                if masks is not None and k < len(masks):
                    m = masks[k]
                    det["area"] = int(m.sum())
                    ys, xs = np.nonzero(m)
                    if len(xs):
                        det["centroid"] = [round(float(xs.mean()), 1),
                                           round(float(ys.mean()), 1)]
                dets.append(det)
            out_frames.append({"t": round(times[min(f_idx, len(times) - 1)], 3),
                               "dets": dets})
        predictor.reset_state(state)
    return {"fps": fps, "width": width, "frames": out_frames,
            "concepts": prompts, "n_frames": len(out_frames)}


POSE_MODELS = {
    "rtmpose-m": (("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                   "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip"),
                  (192, 256)),
    "rtmpose-l": (("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                   "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230606.zip"),
                  (288, 384)),
    "rtmpose-x": (("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                   "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"),
                  (288, 384)),
}


def load_pose(model: str = "rtmpose-x"):
    log(f"loading pose {model}")
    from rtmlib import RTMPose  # type: ignore
    url, size = POSE_MODELS[model]
    est = RTMPose(onnx_model=url, model_input_size=size,
                  backend="onnxruntime", device="cuda")
    log("pose ready")
    return {"est": est, "model": model, "id": model}


def job_pose(req: dict) -> dict:
    """Skeletons for the given boxes, on frames decoded here.

    `boxes` is [{"t": seconds, "box": [x0,y0,x1,y1], "id": track_id}, ...] in
    the coordinate space of `width`.
    """
    import numpy as np
    path = req["video"]
    fps = float(req.get("fps", 25.0))
    width = int(req.get("width", 960))
    by_t: dict[int, list[dict]] = {}
    for b in req.get("boxes", []):
        by_t.setdefault(int(round(b["t"] * fps)), []).append(b)

    with _LOCK:
        if _STATE["pose"] is None:
            _STATE["pose"] = load_pose(req.get("model", "rtmpose-x"))
        est = _STATE["pose"]["est"]
        out = []
        for i, (t, frame) in enumerate(decode(path, fps, width,
                                              float(req.get("start", 0.0)), req.get("end"))):
            group = by_t.get(i)
            if not group:
                continue
            bgr = frame[:, :, ::-1]
            bboxes = np.array([g["box"] for g in group], dtype=np.float32)
            kpts, scores = est(bgr, bboxes=bboxes)
            for k, g in enumerate(group):
                out.append({
                    "t": round(t, 3), "id": g.get("id"),
                    "kp": [[round(float(x), 1), round(float(y), 1)] for x, y in kpts[k]],
                    "sc": [round(float(s), 3) for s in scores[k]],
                })
    return {"fps": fps, "width": width, "poses": out, "n": len(out)}


def job_load(req: dict) -> dict:
    """Load a model up front, on a caller timeout that expects it.

    Without this, the first classification of a scan is the call that downloads
    sixty gigabytes of weights, and it dies on that job's timeout while holding
    the cache lock - which then blocks every retry. Callers warm up first.
    """
    which = req.get("model_kind", "vlm")
    t0 = time.time()
    with _LOCK:
        if which == "vlm" and _STATE["vlm"] is None:
            _STATE["vlm"] = load_vlm(
                req.get("model") or os.environ.get("KLAB_VLM", DEFAULT_VLM),
                req.get("load") or os.environ.get("KLAB_VLM_LOAD", "4bit"))
        elif which == "pose" and _STATE["pose"] is None:
            _STATE["pose"] = load_pose(req.get("model", "rtmpose-x"))
        elif which == "sam" and _STATE["sam"] is None:
            _STATE["sam"] = load_sam(req.get("model") or os.environ.get(
                "KLAB_SAM", "facebook/sam3.1"), req.get("variant", "multiplex"))
    st = _STATE.get(which)
    return {"loaded": which, "id": st.get("id") if isinstance(st, dict) else None,
            "load_s": round(time.time() - t0, 1), "memory": {**vram_status(), **commit_status()}}


def job_cached(req: dict) -> dict:
    """Is this model already on this box's disk? Cheap, and it lets the caller
    warn before committing to an hour of downloading."""
    from huggingface_hub import scan_cache_dir  # type: ignore
    wanted = req.get("model") or os.environ.get("KLAB_VLM", DEFAULT_VLM)
    try:
        cache = scan_cache_dir()
    except Exception as exc:
        return {"model": wanted, "cached": None, "error": str(exc)[:200]}
    for repo in cache.repos:
        if repo.repo_id == wanted:
            return {"model": wanted, "cached": True,
                    "size_gb": round(repo.size_on_disk / 2**30, 2)}
    return {"model": wanted, "cached": False}


JOBS = {
    "load": job_load,
    "cached": job_cached,
    "vlm_classify": job_vlm_classify,
    "vlm_ask": job_vlm_ask,
    "sam_track": job_sam_track,
    "pose": job_pose,
}


def code_version() -> str:
    """Hash of this file. The client compares it with what it is about to push:
    an old worker still holding the port is otherwise invisible, and every new
    job it is sent fails with a confusing `unknown job kind`."""
    import hashlib
    try:
        return hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()[:12]
    except Exception:
        return "?"


def health() -> dict:
    return {
        "ok": True,
        "pid": os.getpid(),
        "code_version": code_version(),
        "python": sys.version.split()[0],
        "loaded": {k: (v["id"] if isinstance(v, dict) and "id" in v else bool(v))
                   for k, v in _STATE.items()},
        "available": {
            "torch": have("torch"),
            "transformers": have("transformers"),
            "bitsandbytes": have("bitsandbytes"),
            "sam3": have("sam3"),
            "rtmlib": have("rtmlib"),
            "onnxruntime": have("onnxruntime") or have("onnxruntime_gpu"),
            "ffmpeg": os.path.exists(ffmpeg_exe()) or ffmpeg_exe() == "ffmpeg",
        },
        "memory": {**vram_status(), **commit_status()},
        "jobs": sorted(JOBS),
        "log": _LOG[-25:],
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # quiet; we do our own
        pass

    def _send(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read(self) -> dict:
        n = int(self.headers.get("content-length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", ""):
            self._send(health())
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        route = self.path.rstrip("/")
        try:
            req = self._read()
        except json.JSONDecodeError as exc:
            self._send({"error": f"bad JSON: {exc}"}, 400)
            return
        try:
            if route == "/health":
                self._send(health())
            elif route == "/unload":
                which = req.get("model", "all")
                for k in list(_STATE):
                    if which in ("all", k):
                        _STATE[k] = None
                try:
                    import gc, torch
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                self._send({"ok": True, "loaded": {k: bool(v) for k, v in _STATE.items()}})
            elif route == "/shutdown":
                self._send({"ok": True, "pid": os.getpid()})
                threading.Timer(0.3, lambda: os._exit(0)).start()
            elif route == "/job":
                kind = req.get("kind")
                fn = JOBS.get(kind)
                if fn is None:
                    self._send({"error": f"unknown job kind {kind!r}"}, 400)
                    return
                t0 = time.time()
                result = fn(req)
                result["elapsed_s"] = round(time.time() - t0, 2)
                self._send(result)
            else:
                self._send({"error": "not found"}, 404)
        except Exception as exc:
            log(f"job failed: {exc}")
            traceback.print_exc()
            self._send({"error": f"{type(exc).__name__}: {exc}",
                        "trace": traceback.format_exc()[-1500:]}, 500)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    log(f"klab worker on {args.host}:{args.port}")
    for k, v in health()["available"].items():
        log(f"  {k:16s} {'yes' if v else 'NO'}")
    mem = health()["memory"]
    if mem.get("commit_free_gb"):
        log(f"  commit headroom  {mem['commit_free_gb']} GB "
            f"(this, not VRAM, is the ceiling)")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
