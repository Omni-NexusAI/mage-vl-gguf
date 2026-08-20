#!/usr/bin/env python3
"""Single-container MP4 gateway for native Mage-VL llama.cpp inference."""

from __future__ import annotations

import asyncio
import base64
import collections
import fcntl
import hashlib
import json
import os
import secrets
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image


LLAMA_HOST = os.getenv("MAGE_LLAMA_HOST", "127.0.0.1")
LLAMA_PORT = int(os.getenv("MAGE_LLAMA_PORT", "8081"))
CACHE_DIR = Path(os.getenv("MAGE_CACHE_DIR", "/cache"))
MAX_UPLOAD_BYTES = int(os.getenv("MAGE_MAX_UPLOAD_MB", "2048")) * 1024 * 1024
MAX_IMAGE_UPLOAD_BYTES = int(os.getenv("MAGE_MAX_IMAGE_UPLOAD_MB", "32")) * 1024 * 1024
IMAGE_MAX_PIXELS = int(os.getenv("MAGE_IMAGE_MAX_PIXELS", "1048576"))
MAX_DURATION_SECONDS = float(os.getenv("MAGE_MAX_DURATION_SECONDS", "3600"))
MAX_WIDTH = int(os.getenv("MAGE_MAX_WIDTH", "3840"))
MAX_HEIGHT = int(os.getenv("MAGE_MAX_HEIGHT", "2160"))
PREPROCESS_TIMEOUT = int(os.getenv("MAGE_PREPROCESS_TIMEOUT", "900"))
MAX_PIXELS = int(os.getenv("MAGE_MAX_PIXELS", "150000"))
SAMPLED_FRAMES = int(os.getenv("MAGE_SAMPLED_FRAMES", "256"))
PREPROCESS_THREADS = int(os.getenv("MAGE_PREPROCESS_THREADS", "1"))
MAX_NEW_TOKENS = int(os.getenv("MAGE_MAX_NEW_TOKENS", "256"))
MAX_PROMPT_CHARS = int(os.getenv("MAGE_MAX_PROMPT_CHARS", "32768"))
PREPROCESS_CONCURRENCY = int(os.getenv("MAGE_PREPROCESS_CONCURRENCY", "1"))
CACHE_MAX_BYTES = int(os.getenv("MAGE_CACHE_MAX_GB", "50")) * 1024 * 1024 * 1024
CAMERA_INGEST_QUEUE_CHUNKS = int(os.getenv("MAGE_CAMERA_INGEST_QUEUE_CHUNKS", "128"))
CAMERA_MAX_CHUNK_BYTES = int(os.getenv("MAGE_CAMERA_MAX_CHUNK_MB", "8")) * 1024 * 1024
LLAMA_SERVER = os.getenv("MAGE_LLAMA_SERVER", "llama-server")
PACKER = os.getenv("MAGE_PACKER", "/opt/mage/pack_mage_codec.py")
STREAMMIND_ADAPTER = os.getenv("MAGE_STREAMMIND_ADAPTER", "/opt/mage/streammind_native.py")
STREAMMIND_INCREMENTAL = os.getenv("MAGE_STREAMMIND_INCREMENTAL", "/opt/mage/live_codec_stream.py")
STREAMMIND_RUNNER = os.getenv("MAGE_STREAMMIND_RUNNER", "/opt/llama/bin/llama-streammind-e2e")
STREAMMIND_EPFE = os.getenv("MAGE_STREAMMIND_EPFE", "/models/mage-streammind-epfe-Q8_0.gguf")
STREAMMIND_CLASSIFIER = os.getenv("MAGE_STREAMMIND_CLASSIFIER", "/models/mage-streammind-cls-Q8_0.gguf")
MAGE_CODEC_STREAM = os.getenv("MAGE_CODEC_STREAM", "/opt/llama/bin/llama-mage-codec-stream")
DCVC_INTRA = os.getenv("MAGE_DCVC_INTRA_GGUF", "/models/mage-dcvc-rt-intra-F16.gguf")
DCVC_INTER = os.getenv("MAGE_DCVC_INTER_GGUF", "/models/mage-dcvc-rt-inter-F16.gguf")
LLAMA_BATCH_SIZE = int(os.getenv("MAGE_BATCH_SIZE", "2048"))
LLAMA_UBATCH_SIZE = int(os.getenv("MAGE_UBATCH_SIZE", "512"))
LLAMA_CACHE_TYPE_K = os.getenv("MAGE_CACHE_TYPE_K", "f16")
LLAMA_CACHE_TYPE_V = os.getenv("MAGE_CACHE_TYPE_V", "f16")
LLAMA_DEVICE = os.getenv("MAGE_LLAMA_DEVICE", "")
INFERENCE_TIMEOUT = int(os.getenv("MAGE_INFERENCE_TIMEOUT", "600"))
TRANSCODE_PRESET = os.getenv("MAGE_TRANSCODE_PRESET", "veryfast")
TRANSCODE_CRF = int(os.getenv("MAGE_TRANSCODE_CRF", "18"))
NATIVE_VIDEO_CODECS = {"h264", "hevc"}
QUALITY_PRESETS = {
    1: {"name": "Fast", "sampled_frames": 96, "max_pixels": 90000},
    2: {"name": "Efficient", "sampled_frames": 160, "max_pixels": 120000},
    3: {"name": "Balanced", "sampled_frames": 256, "max_pixels": 150000},
    4: {"name": "Detailed", "sampled_frames": 288, "max_pixels": 170000},
    5: {"name": "Maximum", "sampled_frames": 320, "max_pixels": 180000},
}

_preprocess_slots = asyncio.Semaphore(PREPROCESS_CONCURRENCY)
_inference_slots = asyncio.Semaphore(1)
_inference_slots_sync = threading.RLock()
_llama_process: subprocess.Popen | None = None
_cache_state_lock = threading.Lock()
_active_cache_keys: dict[str, int] = {}
_model_settings = {
    "ctx_size": int(os.getenv("MAGE_CTX_SIZE", "16384")),
    "batch_size": LLAMA_BATCH_SIZE,
    "ubatch_size": LLAMA_UBATCH_SIZE,
    "cache_type_k": LLAMA_CACHE_TYPE_K,
    "cache_type_v": LLAMA_CACHE_TYPE_V,
}
_restart_lock = asyncio.Lock()
_runtime_switch_lock = threading.Lock()
_vram_baseline = 0
_live_sessions_lock = threading.Lock()
_live_sessions: dict[str, dict] = {}
_live_prompt_dir = CACHE_DIR / "live-prompts"


def _write_live_prompt(session: dict) -> Path:
    """Atomically publish the next native-stream prompt without media persistence."""
    _live_prompt_dir.mkdir(parents=True, exist_ok=True)
    path = Path(session.get("prompt_path") or (_live_prompt_dir / f"{session['id']}.txt"))
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary:
            temporary.write(session["prompt"])
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
    session["prompt_path"] = str(path)
    return path


def _live_public(session: dict) -> dict:
    public = {key: value for key, value in session.items()
              if key not in {"stop", "thread", "process", "workspace", "last_signature",
                              "ingest_url", "camera_ingest_token", "camera_queue", "prompt_path",
                              "startup"}}
    public["results"] = list(public["results"])
    public["errors"] = list(public["errors"])
    startup = session.get("startup", {})
    started = startup.get("started")

    def since_started(name: str) -> float | None:
        marker = startup.get(name)
        if started is None or marker is None:
            return None
        return round(max(0.0, float(marker) - float(started)), 3)

    def duration(start_name: str, end_name: str) -> float | None:
        start = startup.get(start_name)
        end = startup.get(end_name)
        if start is None or end is None:
            return None
        return round(max(0.0, float(end) - float(start)), 3)

    public["startup"] = {
        "phase": startup.get("phase", "creating"),
        "elapsed_seconds": round(max(0.0, time.monotonic() - float(started)), 3)
            if started is not None else None,
        "runtime_switch_seconds": duration("runtime_switch_started", "runtime_switch_finished"),
        "native_spawn_seconds": since_started("native_spawned"),
        "camera_connected_seconds": since_started("camera_connected"),
        "first_camera_chunk_seconds": since_started("first_camera_chunk"),
        "ingest_ready_seconds": since_started("ingest_ready"),
        "first_ingest_dequeued_seconds": since_started("first_ingest_dequeued"),
        "first_canvas_group_seconds": since_started("first_canvas_group"),
        "first_completed_window_seconds": since_started("first_completed_window"),
        "first_response_seconds": since_started("first_response"),
        "ingest_queue_peak": int(startup.get("ingest_queue_peak", 0)),
        "ingest_backpressure_seconds": since_started("ingest_backpressure"),
    }
    samples = [item for item in public["results"] if "live_delay_seconds" in item]
    delays = sorted(float(item["live_delay_seconds"]) for item in samples)
    rtfs = sorted(float(item.get("segment_rtf", 0)) for item in samples)
    def percentile(values: list[float], fraction: float) -> float | None:
        if not values:
            return None
        return values[min(len(values) - 1, max(0, round((len(values) - 1) * fraction)))]
    public["telemetry"] = {
        "samples": len(samples), "delay_current_seconds": delays[-1] if delays else None,
        "delay_p50_seconds": percentile(delays, 0.50),
        "delay_p95_seconds": percentile(delays, 0.95),
        "rtf_p50": percentile(rtfs, 0.50), "rtf_p95": percentile(rtfs, 0.95),
        "pending_segments": session.get("pending_segments", 0),
        "dropped_segments": session.get("dropped_segments", 0),
        "ingest_pending_chunks": session.get("ingest_pending_chunks", 0),
        "ingest_ready": session.get("ingest_ready", False),
        "camera_connected": session.get("camera_connected", False),
        "realtime_stable": bool(samples) and (percentile(rtfs, 0.95) or 99) < 0.8
            and session.get("pending_segments", 0) <= 1,
    }
    return public


def _resolve_live_source(source: str) -> str:
    if source.startswith(("http://127.0.0.1:", "http://localhost:")):
        return source
    if source.startswith(("rtsp://", "rtmp://")) or source.endswith(".m3u8"):
        return source
    if source.startswith(("http://", "https://")):
        # Direct media URLs work without yt-dlp. For web pages (including
        # YouTube), resolve the best video-only/direct stream URL first.
        is_page = any(host in source.casefold() for host in (
            "youtube.com/", "youtu.be/", "twitch.tv/", "vimeo.com/"))
        try:
            result = subprocess.run(
                ["yt-dlp", "--no-playlist", "-f", "bestvideo/best", "-g", source],
                text=True, capture_output=True, timeout=30)
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.splitlines()[0].strip()
            if is_page:
                raise RuntimeError(f"yt-dlp could not resolve this page: {(result.stderr or result.stdout)[-1000:]}")
        except subprocess.TimeoutExpired as exc:
            if is_page:
                raise RuntimeError("yt-dlp timed out while resolving the page") from exc
        except OSError as exc:
            if is_page:
                raise RuntimeError("yt-dlp is required for webpage live sources") from exc
        return source
    raise ValueError("live source must be an RTSP, RTMP, HTTP(S), HLS or supported page URL")


def _stop_upload_runtime() -> None:
    global _llama_process
    with _runtime_switch_lock:
        if _llama_process is None or _llama_process.poll() is not None:
            return
        process = _llama_process
        _llama_process = None
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()


def _native_live_process(session: dict) -> tuple[list[str], dict[str, str]]:
    required = (MAGE_CODEC_STREAM, STREAMMIND_EPFE, STREAMMIND_CLASSIFIER,
                DCVC_INTRA, DCVC_INTER)
    missing = next((path for path in required if not Path(path).is_file()), None)
    if missing:
        raise RuntimeError(f"native live dependency is missing: {missing}")

    mode = session["mode"]
    threshold = session["sensitivity"] if mode in {"significant", "hybrid"} else 0.5
    if mode == "every_change":
        threshold = 0.0
    elif mode == "interval":
        threshold = 1.1

    source = session.get("ingest_url", session["source"])
    command = [MAGE_CODEC_STREAM, _resolve_live_source(source),
               os.getenv("MAGE_MODEL", "/models/mage-vl-backbone-Q8_0.gguf"),
               os.getenv("MAGE_MMPROJ", "/models/mage-vit-mmproj-Q8_0.gguf"),
               STREAMMIND_EPFE, STREAMMIND_CLASSIFIER]
    window = session["window_seconds"]
    sample_fps = session["sample_fps"]
    with _live_sessions_lock:
        prompt_path = _write_live_prompt(session)
    env = os.environ.copy()
    env.update({
        "GGML_VK_VISIBLE_DEVICES": os.getenv("MAGE_LIVE_VULKAN_DEVICE", "0"),
        "MAGE_DCVC_INTRA_GGUF": DCVC_INTRA,
        "MAGE_DCVC_INTER_GGUF": DCVC_INTER,
        "MAGE_DCVC_MAX_HEIGHT": os.getenv("MAGE_DCVC_LIVE_MAX_HEIGHT", "480"),
        "MAGE_SAMPLE_FPS": str(sample_fps),
        "MAGE_GROUP_FRAMES": str(max(1, round(window * sample_fps))),
        "MAGE_QUEUE_GROUPS": str(session["max_pending_segments"]),
        "MAGE_QUEUE_POLICY": "latest" if session["drop_stale"] else "fifo",
        "MAGE_PROMPT": session["prompt"],
        "MAGE_PROMPT_FILE": str(prompt_path),
        "MAGE_GATE_THRESHOLD": str(threshold),
        "MAGE_MIN_GAP_GROUPS": str(max(0, round(session["min_gap_seconds"] / window))),
        "MAGE_INTERVAL_GROUPS": str(max(1, round(session["interval_seconds"] / window)))
            if mode in {"interval", "hybrid"} else "0",
        "MAGE_MAX_TOKENS": str(session["max_tokens"]),
    })
    if source.startswith("rtsp://"):
        env["MAGE_RTSP_TRANSPORT"] = session["rtsp_transport"]
    else:
        env.pop("MAGE_RTSP_TRANSPORT", None)
    return command, env


def _native_live_result(session: dict, record: dict, meta: dict,
                        decisions: list[dict], live_started: float) -> dict:
    peak = float(record.get("peak_probability", 0))
    generation_seconds = float(record.get("generation_ms", 0)) / 1000
    source_start = float(record.get("source_start_seconds", meta.get("source_start_seconds", 0)))
    source_end = float(record.get("source_end_seconds", meta.get("source_end_seconds", 0)))
    encode_count = int(record.get("vision_encode_count", meta.get("vision_encode_count", 0)))
    elapsed = time.monotonic() - live_started
    return {
        "segment": int(record["segment"]), "timestamp": time.time(),
        "window_seconds": session["window_seconds"], "changed": peak >= 0.5,
        "significant": peak >= session["sensitivity"],
        "triggered": record["event"] == "response",
        "gate": {"peak_probability": peak, "timestamps": len(decisions)},
        "answer": record.get("answer"), "request_seconds": generation_seconds,
        "preprocess_seconds": float(record.get("preprocess_seconds", 0)),
        "source_duration_seconds": source_end - source_start,
        "source_end_seconds": source_end,
        "readiness_stop_reason": record.get("readiness_stop_reason"),
        "sampled_frames": int(record.get("sampled_frames", meta.get("frames", 0))),
        "source_width": int(record.get("source_width", meta.get("source_width", 0))),
        "source_height": int(record.get("source_height", meta.get("source_height", 0))),
        "source_fps": float(record.get("source_fps", meta.get("source_fps", 0))),
        "stream_elapsed_seconds": elapsed, "live_delay_seconds": max(0.0, elapsed-source_end),
        "segment_rtf": generation_seconds / max(0.001, session["window_seconds"]),
        "pending_segments": int(record.get("pending_segments", 0)),
        "vision_encode_count": encode_count, "shared_vision_embeddings": encode_count == 1,
    }


def _run_live_session(session_id: str) -> None:
    """Run native FFmpeg decode -> DCVC-RT -> Mage-ViT -> StreamMind -> Qwen."""
    with _live_sessions_lock:
        session = _live_sessions[session_id]
    global _llama_process
    process = None
    try:
        session["startup"]["phase"] = "stopping_upload_runtime"
        session["startup"]["runtime_switch_started"] = time.monotonic()
        _stop_upload_runtime()
        session["startup"]["runtime_switch_finished"] = time.monotonic()
        session["startup"]["phase"] = "preparing_native_runner"
        command, env = _native_live_process(session)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, bufsize=1, env=env, start_new_session=True)
        session["process"] = process
        session["startup"]["native_spawned"] = time.monotonic()
        session["startup"]["phase"] = (
            "waiting_for_camera" if session.get("camera_mode") else "opening_stream"
        )
        stderr_tail: collections.deque[str] = collections.deque(maxlen=200)

        def drain_stderr() -> None:
            assert process and process.stderr
            for error_line in process.stderr:
                stderr_tail.append(error_line)

        threading.Thread(target=drain_stderr, daemon=True).start()
        session["status"] = "running"
        assert process.stdout
        decisions: dict[int, list[dict]] = {}
        group_meta: dict[int, dict] = {}
        live_started = time.monotonic()
        for line in process.stdout:
            if session["stop"].is_set():
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("event") == "segment_dropped":
                session["dropped_segments"] = int(record.get("dropped_segments", 0))
                session["pending_segments"] = int(record.get("pending_segments", 0))
                continue
            if record.get("event") == "segment_submitted":
                session["pending_segments"] = int(record.get("pending_segments", 0))
                continue
            if record.get("event") == "canvas_group":
                session["startup"].setdefault("first_canvas_group", time.monotonic())
                session["startup"]["phase"] = "processing_first_window"
                group_meta[int(record.get("segment", -1))] = record
                continue
            if record.get("event") not in {None, "response", "suppressed"}:
                continue
            try:
                segment = int(record.get("segment", -1))
            except (TypeError, ValueError):
                continue
            if "decision" in record:
                decisions.setdefault(segment, []).append(record)
                continue
            if record.get("event") not in {"response", "suppressed"}:
                continue
            meta = group_meta.pop(segment, {})
            result = _native_live_result(session, record, meta,
                                         decisions.get(segment, []), live_started)
            session["startup"].setdefault("first_completed_window", time.monotonic())
            if record.get("event") == "response":
                session["startup"].setdefault("first_response", time.monotonic())
            session["startup"]["phase"] = "streaming"
            session["results"].append(result)
            session["results"][:] = session["results"][-session["history_limit"]:]
            session["processed_segments"] += 1
            decisions.pop(segment, None)
        if session["stop"].is_set():
            session["status"] = "stopped"
        else:
            code = process.wait()
            if code:
                detail = "".join(stderr_tail)[-2000:]
                raise RuntimeError(f"native live runner exited with status {code}: {detail}")
            session["status"] = "stopped"
    except Exception as exc:
        session["status"] = "error"
        session["errors"].append({"timestamp": time.time(), "message": str(exc)[-2000:]})
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
        session.pop("process", None)
        prompt_path = session.pop("prompt_path", None)
        if prompt_path:
            Path(prompt_path).unlink(missing_ok=True)
        if session.get("camera_mode"):
            session["camera_connected"] = False
            session["stop"].set()
        if session["status"] == "stopping":
            session["status"] = "stopped"
        with _runtime_switch_lock:
            if _llama_process is None and not any(
                    s is not session and s["status"] in {"starting", "running", "stopping"}
                    for s in _live_sessions.values()):
                try:
                    _llama_process = _start_llama()
                except Exception as exc:
                    session["errors"].append({"timestamp": time.time(),
                                              "message": f"failed to restore upload runtime: {exc}"})
        session["finished_at"] = time.time()


class InferenceRequestError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _read_number(path: Path) -> int:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return 0


def _read_amd_vram() -> tuple[int, int, str]:
    """Best-effort DRM VRAM counters for the configured Vulkan device."""
    render = Path(os.getenv("MAGE_VULKAN_DEVICE", "/dev/dri/renderD128")).name
    for node in Path("/sys/class/drm").glob("card[0-9]*"):
        device = node / "device"
        # Match the render node through the device's drm children.
        if not (device / "drm" / render).exists():
            continue
        used = _read_number(device / "mem_info_vram_used")
        total = _read_number(device / "mem_info_vram_total")
        if total:
            return used, total, node.name
    return 0, 0, ""


def _process_rss(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _nvidia_pid_vram(pid: int) -> tuple[int, int]:
    try:
        result = subprocess.run([
            "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"
        ], text=True, capture_output=True, timeout=3)
        used = sum(int(parts[1].strip()) * 1024 * 1024 for line in result.stdout.splitlines()
                   if len(parts := line.split(",")) == 2 and int(parts[0].strip()) == pid)
        total_result = subprocess.run([
            "nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"
        ], text=True, capture_output=True, timeout=3)
        total = sum(int(line.strip()) * 1024 * 1024 for line in total_result.stdout.splitlines() if line.strip())
        return used, total
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0, 0


def _llama_url(path: str) -> str:
    return f"http://{LLAMA_HOST}:{LLAMA_PORT}{path}"


def _wait_llama(process: subprocess.Popen, timeout: int = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(_llama_url("/health"), timeout=1):
                return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("llama-server did not become healthy")


def _start_llama(settings: dict | None = None) -> subprocess.Popen:
    settings = settings or _model_settings
    model = os.getenv("MAGE_MODEL", "/models/mage-vl-backbone-Q8_0.gguf")
    mmproj = os.getenv("MAGE_MMPROJ", "/models/mage-vit-mmproj-Q8_0.gguf")
    command = [
        LLAMA_SERVER, "--model", model, "--mmproj", mmproj,
        "--host", LLAMA_HOST, "--port", str(LLAMA_PORT),
        "--n-gpu-layers", "99", "--ctx-size", str(settings["ctx_size"]),
        "--parallel", "1", "--flash-attn", "on",
        "--batch-size", str(settings["batch_size"]),
        "--ubatch-size", str(settings["ubatch_size"]),
        "--cache-type-k", settings["cache_type_k"],
        "--cache-type-v", settings["cache_type_v"],
        "--no-cache-prompt", "--cache-ram", "0",
    ]
    if LLAMA_DEVICE:
        command.extend(["--device", LLAMA_DEVICE])
    process = subprocess.Popen(command)
    _wait_llama(process)
    return process


async def _watch_llama(process: subprocess.Popen) -> None:
    while True:
        await asyncio.sleep(2)
        if process.poll() is not None:
            if process is not _llama_process:
                return
            # Uvicorn is PID 1 in the container. Terminating it lets Docker's
            # restart policy recreate the complete gateway/model process tree.
            os.kill(os.getpid(), signal.SIGTERM)
            return


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _llama_process, _vram_baseline
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _vram_baseline = _read_amd_vram()[0]
    _llama_process = _start_llama()
    watchdog = asyncio.create_task(_watch_llama(_llama_process))
    try:
        yield
    finally:
        watchdog.cancel()
        with _live_sessions_lock:
            for session in _live_sessions.values():
                session["stop"].set()
        if _llama_process and _llama_process.poll() is None:
            _llama_process.terminate()
            try:
                _llama_process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _llama_process.kill()


app = FastAPI(title="Mage-VL native video gateway", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(Path(__file__).with_name("frontend.html"), media_type="text/html")


@app.get("/v1/system/metrics")
def system_metrics():
    llama_pid = _llama_process.pid if _llama_process and _llama_process.poll() is None else 0
    gateway_rss = _process_rss(os.getpid())
    llama_rss = _process_rss(llama_pid) if llama_pid else 0
    amd_used, amd_total, card = _read_amd_vram()
    nv_used, nv_total = _nvidia_pid_vram(llama_pid) if llama_pid else (0, 0)
    if nv_total:
        vram = {"used_bytes": nv_used, "total_bytes": nv_total, "method": "nvidia-smi per process"}
    elif amd_total:
        vram = {
            "used_bytes": max(0, amd_used - _vram_baseline), "device_used_bytes": amd_used,
            "total_bytes": amd_total, "method": f"DRM {card} device delta from startup baseline",
        }
    else:
        vram = {"used_bytes": None, "total_bytes": None, "method": "unavailable"}
    return {
        "ram": {"gateway_rss_bytes": gateway_rss, "llama_rss_bytes": llama_rss,
                "total_rss_bytes": gateway_rss + llama_rss, "method": "/proc RSS"},
        "vram": vram,
        "model_pid": llama_pid,
        "settings": dict(_model_settings),
        "limits": {
            "upload_bytes": MAX_UPLOAD_BYTES,
            "duration_seconds": MAX_DURATION_SECONDS,
            "max_width": MAX_WIDTH,
            "max_height": MAX_HEIGHT,
        },
    }


@app.get("/v1/system/settings")
def model_settings():
    return dict(_model_settings)


@app.post("/v1/system/restart")
async def restart_model(
    ctx_size: int = Form(...), batch_size: int = Form(...), ubatch_size: int = Form(...),
    cache_type_k: str = Form(...), cache_type_v: str = Form(...),
):
    global _llama_process
    if ctx_size < 2048 or ctx_size > 131072 or batch_size < 128 or batch_size > 8192:
        raise HTTPException(400, "context or batch size is outside the safe range")
    if ubatch_size < 32 or ubatch_size > batch_size:
        raise HTTPException(400, "ubatch must be between 32 and batch size")
    allowed_cache = {"f16", "q8_0", "q4_0"}
    if cache_type_k not in allowed_cache or cache_type_v not in allowed_cache:
        raise HTTPException(400, "unsupported KV cache type")
    async with _restart_lock:
        old = _llama_process
        old_settings = dict(_model_settings)
        pending_settings = dict(ctx_size=ctx_size, batch_size=batch_size, ubatch_size=ubatch_size,
                                cache_type_k=cache_type_k, cache_type_v=cache_type_v)
        _llama_process = None
        if old and old.poll() is None:
            old.terminate()
            try:
                await asyncio.to_thread(old.wait, 20)
            except subprocess.TimeoutExpired:
                old.kill()
        try:
            new_process = await asyncio.to_thread(_start_llama, pending_settings)
        except Exception as exc:
            try:
                _llama_process = await asyncio.to_thread(_start_llama, old_settings)
                asyncio.create_task(_watch_llama(_llama_process))
            except Exception:
                os.kill(os.getpid(), signal.SIGTERM)
            raise HTTPException(500, f"model restart failed; previous settings restored: {exc}") from exc
        _llama_process = new_process
        _model_settings.clear()
        _model_settings.update(pending_settings)
        asyncio.create_task(_watch_llama(new_process))
        return {"status": "ok", "settings": dict(_model_settings), "model_pid": new_process.pid}


def _visual_manifest(key: str, time_offset: float = 0) -> dict:
    asset = CACHE_DIR / "assets" / key
    meta = json.loads((asset / "meta.json").read_text())
    positions = __import__("numpy").load(asset / "src_patch_position.npy", allow_pickle=False)
    files = meta["canvas_files"]
    if not files or len(positions) % len(files):
        raise ValueError("invalid cached canvas metadata")
    fps = float(meta["fps"])
    per_canvas = len(positions) // len(files)
    manifest, all_frames = [], set()
    for index, filename in enumerate(files):
        frame_ids = positions[index * per_canvas:(index + 1) * per_canvas, 0]
        frame_ids = sorted({int(value) for value in frame_ids if value >= 0})
        if not frame_ids:
            continue
        timestamps = [round(time_offset + value / fps, 3) for value in frame_ids]
        all_frames.update(frame_ids)
        manifest.append({
            "index": index,
            "url": f"/v1/video/previews/{key}/{filename}",
            "start_seconds": timestamps[0],
            "end_seconds": timestamps[-1],
            "timestamps": timestamps,
            "source_frames": frame_ids,
        })
    all_frames = sorted(all_frames)
    # One representative full frame per codec window (four canvases). These
    # are a readable overview, while "all" preserves every patch source time.
    highlights = []
    for offset in range(0, len(manifest), 4):
        window = sorted({frame for item in manifest[offset:offset + 4] for frame in item["source_frames"]})
        if window:
            highlights.append(window[len(window) // 2])
    return {
        "canvases": manifest,
        "highlights": [{"frame": frame, "seconds": round(time_offset + frame / fps, 3),
                        "url": f"/v1/video/frames/{key}/{frame}.jpg"} for frame in highlights],
        "frames": [{"frame": frame, "seconds": round(time_offset + frame / fps, 3),
                    "url": f"/v1/video/frames/{key}/{frame}.jpg"} for frame in all_frames],
    }


@app.get("/v1/video/previews/{key}/{filename}")
def video_preview(key: str, filename: str):
    if len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
        raise HTTPException(404, "preview not found")
    if not filename.startswith("canvas_") or Path(filename).name != filename:
        raise HTTPException(404, "preview not found")
    path = CACHE_DIR / "assets" / key / filename
    if not path.is_file():
        raise HTTPException(404, "preview not found")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/v1/video/frames/{key}/{frame}.jpg")
def video_frame(key: str, frame: int):
    if len(key) != 64 or any(char not in "0123456789abcdef" for char in key) or frame < 0:
        raise HTTPException(404, "frame not found")
    asset = CACHE_DIR / "assets" / key
    output = asset / "previews" / f"{frame}.jpg"
    meta_path = asset / "meta.json"
    if not meta_path.is_file():
        raise HTTPException(404, "frame not found")
    positions = __import__("numpy").load(asset / "src_patch_position.npy", allow_pickle=False)
    if frame not in positions[:, 0]:
        raise HTTPException(404, "frame was not analyzed")
    if not output.is_file():
        meta = json.loads(meta_path.read_text())
        source = Path(meta["video"])
        # The temporary source path is intentionally not durable. Extract from
        # a retained, normalized preview copy generated during preparation.
        source = asset / "source-preview.mp4"
        if not source.is_file():
            raise HTTPException(410, "frame preview source expired")
        output.parent.mkdir(exist_ok=True)
        temp = output.with_suffix(".tmp.jpg")
        result = subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source), "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1",
            "-q:v", "3", str(temp),
        ], capture_output=True, timeout=60)
        if result.returncode or not temp.is_file():
            raise HTTPException(500, "could not extract frame preview")
        temp.replace(output)
    return FileResponse(output, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


def _probe(path: Path) -> dict:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,duration:format=duration",
        "-of", "json", str(path),
    ]
    result = subprocess.run(command, text=True, capture_output=True, timeout=30)
    if result.returncode:
        raise ValueError((result.stderr or "ffprobe failed")[-1000:])
    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise ValueError("file has no video stream")
    stream = data["streams"][0]
    duration = float(stream.get("duration") or data.get("format", {}).get("duration") or 0)
    return {
        "codec": stream.get("codec_name", ""),
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "duration": duration,
    }


def _validate_probe(info: dict) -> None:
    if info["duration"] <= 0 or info["duration"] > MAX_DURATION_SECONDS:
        raise ValueError(f"duration must be within 0..{MAX_DURATION_SECONDS:g} seconds")
    if info["width"] <= 0 or info["height"] <= 0:
        raise ValueError("invalid video dimensions")
    if info["width"] > MAX_WIDTH or info["height"] > MAX_HEIGHT:
        raise ValueError(f"dimensions exceed {MAX_WIDTH}x{MAX_HEIGHT}")


def _quality_settings(level: int) -> dict:
    if level not in QUALITY_PRESETS:
        raise ValueError("quality must be between 1 and 5")
    return QUALITY_PRESETS[level]


def _cache_key(content_hash: str, quality: int = 3, start_seconds: float = 0, end_seconds: float = 0) -> str:
    settings = _quality_settings(quality)
    config = {
        "format": 3,
        "codec_video_prep": "0.2.5",
        "quality": quality,
        "clip": [round(start_seconds, 3), round(end_seconds, 3)],
        "max_pixels": settings["max_pixels"],
        "sampled_frames": settings["sampled_frames"],
        "grouping_mode": "readiness",
        "group_size": 32,
        "images_per_group": 4,
        "patch": 16,
        "readiness_sum_threshold": 0,
        "min_group_frames": 8,
        "max_group_frames": 64,
        "avoid_keyframes": True,
        "canvas_format": "jpg",
        "normalizer": {"codec": "h264", "preset": TRANSCODE_PRESET, "crf": TRANSCODE_CRF},
    }
    raw = content_hash + json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _enforce_cache_limit(keep_key: str) -> None:
    bundles_dir = CACHE_DIR / "bundles"
    assets_dir = CACHE_DIR / "assets"
    with _cache_state_lock:
        entries = []
        total = 0
        for bundle in bundles_dir.glob("*.mcv"):
            key = bundle.stem
            asset = assets_dir / key
            try:
                size = bundle.stat().st_size
                mtime = bundle.stat().st_mtime
            except FileNotFoundError:
                continue
            if asset.exists():
                size += sum(p.stat().st_size for p in asset.rglob("*") if p.is_file())
            total += size
            entries.append((mtime, key, size, bundle, asset))
        for _, key, size, bundle, asset in sorted(entries):
            if total <= CACHE_MAX_BYTES:
                break
            if key == keep_key or _active_cache_keys.get(key, 0):
                continue
            bundle.unlink(missing_ok=True)
            shutil.rmtree(asset, ignore_errors=True)
            total -= size


def _activate_cache_key(key: str) -> None:
    with _cache_state_lock:
        _active_cache_keys[key] = _active_cache_keys.get(key, 0) + 1


def _deactivate_cache_key(key: str) -> None:
    with _cache_state_lock:
        remaining = _active_cache_keys.get(key, 0) - 1
        if remaining > 0:
            _active_cache_keys[key] = remaining
        else:
            _active_cache_keys.pop(key, None)


def _normalize_video(video: Path, destination: Path, codec: str,
                     start_seconds: float = 0, end_seconds: float = 0) -> tuple[Path, bool, float]:
    clipped = start_seconds > 0 or end_seconds > 0
    if codec in NATIVE_VIDEO_CODECS and not clipped:
        return video, False, 0.0
    started = time.monotonic()
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
    ]
    if start_seconds > 0:
        command.extend(["-ss", f"{start_seconds:.3f}"])
    command.extend(["-i", str(video)])
    if end_seconds > 0:
        command.extend(["-t", f"{end_seconds - start_seconds:.3f}"])
    command.extend([
        "-map", "0:v:0", "-an", "-c:v", "libx264",
        "-preset", TRANSCODE_PRESET, "-crf", str(TRANSCODE_CRF),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination),
    ])
    result = subprocess.run(command, text=True, capture_output=True, timeout=PREPROCESS_TIMEOUT)
    if result.returncode or not destination.is_file() or destination.stat().st_size == 0:
        detail = (result.stderr or result.stdout or "ffmpeg produced no output")[-2000:]
        raise ValueError(f"video codec {codec!r} could not be converted to H.264: {detail}")
    return destination, True, time.monotonic() - started


def _prepare_bundle(video: Path, content_hash: str, source_codec: str, quality: int = 3,
                    start_seconds: float = 0, end_seconds: float = 0) -> tuple[Path, str, bool, float, bool, float]:
    settings = _quality_settings(quality)
    key = _cache_key(content_hash, quality, start_seconds, end_seconds)
    bundle = CACHE_DIR / "bundles" / f"{key}.mcv"
    lock_path = CACHE_DIR / "locks" / f"{key}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = lock_path.open("w")
    fcntl.flock(lock_handle, fcntl.LOCK_EX)
    if bundle.exists():
        os.utime(bundle, None)
        _activate_cache_key(key)
        lock_handle.close()
        return bundle, key, True, 0.0, source_codec not in NATIVE_VIDEO_CODECS, 0.0
    asset = CACHE_DIR / "assets" / key
    bundle.parent.mkdir(parents=True, exist_ok=True)
    asset.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    temp_asset = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=asset.parent))
    temp_bundle = bundle.with_suffix(f".{os.getpid()}.tmp")
    try:
        normalized, transcoded, normalize_seconds = _normalize_video(
            video, video.with_name("normalized-h264.mp4"), source_codec, start_seconds, end_seconds)
        command = [
            "codec-video-prep", "--video", str(normalized), "--out_dir", str(temp_asset),
            "--num_sampled_frames", str(settings["sampled_frames"]),
            "--grouping_mode", "readiness", "--group_size", "32",
            "--images_per_group", "4", "--patch", "16",
            "--max_pixels", str(settings["max_pixels"]), "--readiness_sum_threshold", "0",
            "--min_group_frames", "8", "--max_group_frames", "64",
            "--avoid_keyframes", "--canvas_format", "jpg",
        ]
        if PREPROCESS_THREADS > 0:
            command.extend(["--thread_count", str(PREPROCESS_THREADS)])
        result = subprocess.run(command, text=True, capture_output=True, timeout=PREPROCESS_TIMEOUT)
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout)[-2000:])
        subprocess.run(["python3", PACKER, str(temp_asset), str(temp_bundle)],
                       check=True, timeout=120)
        # Keep a local visual-only source for lazy full-frame previews. This is
        # private cache data and follows the same LRU lifecycle as the bundle.
        shutil.copy2(normalized, temp_asset / "source-preview.mp4")
        if asset.exists():
            shutil.rmtree(asset)
        temp_asset.rename(asset)
        temp_bundle.replace(bundle)
        _activate_cache_key(key)
        _enforce_cache_limit(key)
    except Exception:
        shutil.rmtree(temp_asset, ignore_errors=True)
        temp_bundle.unlink(missing_ok=True)
        raise
    finally:
        lock_handle.close()
    return bundle, key, False, time.monotonic() - started, transcoded, normalize_seconds


def _infer(media_path: Path, prompt: str, max_tokens: int, media_type: str = "input_video",
           mime_type: str = "application/octet-stream", json_schema: dict | None = None) -> dict:
    with _inference_slots_sync:
        return _infer_unlocked(media_path, prompt, max_tokens, media_type, mime_type, json_schema)


def _infer_unlocked(media_path: Path, prompt: str, max_tokens: int, media_type: str,
                    mime_type: str, json_schema: dict | None) -> dict:
    media = base64.b64encode(media_path.read_bytes()).decode("ascii")
    if media_type == "image_url":
        media_part = {"type": "image_url", "image_url": {
            "url": f"data:{mime_type};base64,{media}",
        }}
    else:
        media_part = {"type": media_type, media_type: {"data": media}}
    payload = {
        "model": "mage-vl",
        "messages": [{"role": "user", "content": [
            media_part,
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }
    if json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "mage_live_decision", "strict": True, "schema": json_schema},
        }
    request = urllib.request.Request(
        _llama_url("/v1/chat/completions"), data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=INFERENCE_TIMEOUT) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:
            body = json.loads(raw)
            detail = body.get("error", {}).get("message") or body.get("detail") or raw
        except json.JSONDecodeError:
            detail = raw
        raise InferenceRequestError(exc.code, str(detail)[-2000:]) from exc


LIVE_DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "people": {"type": "integer", "minimum": 0},
        "scene": {"type": "string", "maxLength": 80},
        "actions": {"type": "string", "maxLength": 100},
        "visible_text": {"type": "string", "maxLength": 80},
        "alarm": {"type": "boolean"},
        "important_change": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["people", "scene", "actions", "visible_text", "alarm", "important_change", "confidence"],
    "additionalProperties": False,
}


def _prepare_ephemeral_bundle(video: Path, source_codec: str, quality: int,
                              workspace: Path) -> tuple[Path, float, bool, float, int]:
    """Prepare one live window without writing to the persistent preview cache."""
    workspace.mkdir(parents=True, exist_ok=True)
    settings = _quality_settings(quality)
    started = time.monotonic()
    normalized, transcoded, normalize_seconds = _normalize_video(
        video, workspace / "normalized-h264.mp4", source_codec)
    asset = workspace / "codec"
    bundle = workspace / "window.mcv"
    command = [
        "codec-video-prep", "--video", str(normalized), "--out_dir", str(asset),
        "--num_sampled_frames", str(settings["sampled_frames"]),
        "--grouping_mode", "readiness", "--group_size", "32",
        "--images_per_group", "4", "--patch", "16",
        "--max_pixels", str(settings["max_pixels"]), "--readiness_sum_threshold", "0",
        "--min_group_frames", "8", "--max_group_frames", "64",
        "--avoid_keyframes", "--canvas_format", "jpg",
    ]
    if PREPROCESS_THREADS > 0:
        command.extend(["--thread_count", str(PREPROCESS_THREADS)])
    result = subprocess.run(command, text=True, capture_output=True, timeout=PREPROCESS_TIMEOUT)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-2000:])
    subprocess.run(["python3", PACKER, str(asset), str(bundle)], check=True,
                   capture_output=True, text=True, timeout=120)
    canvas_count = sum(1 for _ in asset.glob("canvas_*.*"))
    return bundle, time.monotonic() - started, transcoded, normalize_seconds, canvas_count


async def _save_upload(upload: UploadFile, destination: Path, limit: int = MAX_UPLOAD_BYTES) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with destination.open("wb") as handle:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise ValueError(f"upload exceeds {limit // (1024 * 1024)} MiB")
            digest.update(chunk)
            handle.write(chunk)
    return digest.hexdigest(), size


@app.get("/health")
def health():
    with _live_sessions_lock:
        live_active = any(not s.get("finished_at")
                          and s["status"] in {"starting", "running", "stopping"}
                          for s in _live_sessions.values())
    if live_active:
        return JSONResponse({"status": "ok", "runtime": "live"})
    healthy = _llama_process is not None and _llama_process.poll() is None
    if healthy:
        try:
            with urllib.request.urlopen(_llama_url("/health"), timeout=1) as response:
                healthy = response.status == 200
        except Exception:
            healthy = False
    return JSONResponse({"status": "ok" if healthy else "error"}, status_code=200 if healthy else 503)


@app.post("/v1/image/analyze")
async def analyze_image(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    max_tokens: int = Form(MAX_NEW_TOKENS),
):
    if not prompt.strip():
        raise HTTPException(400, "prompt must not be empty")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(400, f"prompt exceeds {MAX_PROMPT_CHARS} characters")
    if max_tokens < 1 or max_tokens > MAX_NEW_TOKENS:
        raise HTTPException(400, f"max_tokens must be between 1 and {MAX_NEW_TOKENS}")
    temp_dir = Path(tempfile.mkdtemp(prefix="mage-image-"))
    path = temp_dir / "input.image"
    try:
        _, size = await _save_upload(image, path, MAX_IMAGE_UPLOAD_BYTES)
        try:
            with Image.open(path) as decoded:
                image_format = decoded.format
                width, height = decoded.size
                decoded.verify()
        except Exception as exc:
            raise ValueError(f"invalid image: {exc}") from exc
        if image_format not in {"JPEG", "PNG"}:
            raise ValueError("unsupported image format; expected JPEG or PNG")
        if width > MAX_WIDTH or height > MAX_HEIGHT:
            raise ValueError(f"dimensions exceed {MAX_WIDTH}x{MAX_HEIGHT}")
        infer_path = path
        processed_width, processed_height = width, height
        if width * height > IMAGE_MAX_PIXELS:
            scale = (IMAGE_MAX_PIXELS / (width * height)) ** 0.5
            processed_width = max(1, int(width * scale))
            processed_height = max(1, int(height * scale))
            infer_path = temp_dir / "resized.jpg"
            with Image.open(path) as decoded:
                decoded.convert("RGB").resize(
                    (processed_width, processed_height), Image.Resampling.LANCZOS
                ).save(infer_path, format="JPEG", quality=95)
            mime_type = "image/jpeg"
        else:
            mime_type = {"JPEG": "image/jpeg", "PNG": "image/png"}[image_format]
        async with _inference_slots:
            response = await asyncio.to_thread(
                _infer, infer_path, prompt, max_tokens, "image_url", mime_type)
        response["mage_image"] = {
            "format": image_format.lower(), "width": width, "height": height,
            "processed_width": processed_width, "processed_height": processed_height,
            "upload_bytes": size, "max_pixels": IMAGE_MAX_PIXELS,
        }
        return response
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except InferenceRequestError as exc:
        status = 422 if 400 <= exc.status < 500 else 502
        raise HTTPException(status, exc.detail) from exc
    except Exception as exc:
        raise HTTPException(500, f"image analysis failed: {exc}") from exc
    finally:
        await image.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/v1/video/analyze")
async def analyze_video(
    video: UploadFile = File(...),
    prompt: str = Form(...),
    max_tokens: int = Form(MAX_NEW_TOKENS),
    quality: int = Form(3),
    start_seconds: float = Form(0),
    end_seconds: float = Form(0),
):
    if not prompt.strip():
        raise HTTPException(400, "prompt must not be empty")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(400, f"prompt exceeds {MAX_PROMPT_CHARS} characters")
    if max_tokens < 1 or max_tokens > MAX_NEW_TOKENS:
        raise HTTPException(400, f"max_tokens must be between 1 and {MAX_NEW_TOKENS}")
    temp_dir = Path(tempfile.mkdtemp(prefix="mage-upload-"))
    path = temp_dir / "input.mp4"
    active_cache_key = None
    try:
        content_hash, size = await _save_upload(video, path)
        info = await asyncio.to_thread(_probe, path)
        _validate_probe(info)
        if start_seconds < 0 or end_seconds < 0 or start_seconds >= info["duration"]:
            raise ValueError("invalid analysis range")
        if end_seconds == 0:
            end_seconds = info["duration"]
        if end_seconds > info["duration"] + 0.1 or end_seconds - start_seconds < 0.25:
            raise ValueError("analysis range must be at least 0.25 seconds and within the video")
        async with _preprocess_slots:
            bundle, active_cache_key, cache_hit, preprocess_seconds, transcoded, normalize_seconds = await asyncio.to_thread(
                _prepare_bundle, path, content_hash, info["codec"], quality, start_seconds, end_seconds)
        async with _inference_slots:
            response = await asyncio.to_thread(_infer, bundle, prompt, max_tokens)
        response["mage_video"] = {
            **info, "upload_bytes": size, "cache_hit": cache_hit,
            "preprocess_seconds": preprocess_seconds,
            "transcoded": transcoded, "normalize_seconds": normalize_seconds,
            "inference_codec": "h264" if transcoded else info["codec"],
            "canvas_count": sum(1 for _ in (CACHE_DIR / "assets" / _cache_key(content_hash, quality, start_seconds, end_seconds)).glob("canvas_*.*")),
            "quality": _quality_settings(quality),
            "range": {"start_seconds": start_seconds, "end_seconds": end_seconds},
        }
        return response
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except InferenceRequestError as exc:
        status = 422 if 400 <= exc.status < 500 else 502
        raise HTTPException(status, exc.detail) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "video preprocessing timed out") from exc
    except Exception as exc:
        raise HTTPException(500, f"video analysis failed: {exc}") from exc
    finally:
        if active_cache_key is not None:
            _deactivate_cache_key(active_cache_key)
        await video.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/v1/video/prepare")
async def prepare_video(
    video: UploadFile = File(...),
    quality: int = Form(3),
    start_seconds: float = Form(0),
    end_seconds: float = Form(0),
):
    """Preprocess a video and expose the exact codec canvases sent to Mage-ViT."""
    temp_dir = Path(tempfile.mkdtemp(prefix="mage-preview-"))
    path = temp_dir / "input.mp4"
    active_cache_key = None
    try:
        content_hash, size = await _save_upload(video, path)
        info = await asyncio.to_thread(_probe, path)
        _validate_probe(info)
        if start_seconds < 0 or end_seconds < 0 or start_seconds >= info["duration"]:
            raise ValueError("invalid analysis range")
        if end_seconds == 0:
            end_seconds = info["duration"]
        if end_seconds > info["duration"] + 0.1 or end_seconds - start_seconds < 0.25:
            raise ValueError("analysis range must be at least 0.25 seconds and within the video")
        async with _preprocess_slots:
            bundle, active_cache_key, cache_hit, preprocess_seconds, transcoded, normalize_seconds = await asyncio.to_thread(
                _prepare_bundle, path, content_hash, info["codec"], quality, start_seconds, end_seconds)
        visual = await asyncio.to_thread(_visual_manifest, active_cache_key, start_seconds)
        return {
            "cache_key": active_cache_key,
            "bundle_bytes": bundle.stat().st_size,
            "upload_bytes": size,
            "cache_hit": cache_hit,
            "preprocess_seconds": preprocess_seconds,
            "transcoded": transcoded,
            "normalize_seconds": normalize_seconds,
            "video": info,
            "range": {"start_seconds": start_seconds, "end_seconds": end_seconds},
            **visual,
            "quality": _quality_settings(quality),
        }
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "video preprocessing timed out") from exc
    except Exception as exc:
        raise HTTPException(500, f"video preparation failed: {exc}") from exc
    finally:
        if active_cache_key is not None:
            _deactivate_cache_key(active_cache_key)
        await video.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/v1/video/analyze-prepared")
async def analyze_prepared_video(
    cache_key: str = Form(...),
    prompt: str = Form(...),
    max_tokens: int = Form(MAX_NEW_TOKENS),
):
    if len(cache_key) != 64 or any(char not in "0123456789abcdef" for char in cache_key):
        raise HTTPException(400, "invalid cache key")
    if not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(400, "invalid prompt")
    if max_tokens < 1 or max_tokens > MAX_NEW_TOKENS:
        raise HTTPException(400, f"max_tokens must be between 1 and {MAX_NEW_TOKENS}")
    bundle = CACHE_DIR / "bundles" / f"{cache_key}.mcv"
    if not bundle.is_file():
        raise HTTPException(404, "prepared video expired; upload it again")
    _activate_cache_key(cache_key)
    try:
        async with _inference_slots:
            response = await asyncio.to_thread(_infer, bundle, prompt, max_tokens)
        meta = json.loads((CACHE_DIR / "assets" / cache_key / "meta.json").read_text())
        response["mage_video"] = {
            "codec": meta.get("codec_name"),
            "width": meta.get("stream_hw", [0, 0])[1],
            "height": meta.get("stream_hw", [0, 0])[0],
            "duration": meta.get("metadata", {}).get("duration"),
            "cache_hit": True,
            "preprocess_seconds": 0.0,
            "canvas_count": len(meta.get("canvas_files", [])),
            "max_pixels": MAX_PIXELS,
            "sampled_frames": SAMPLED_FRAMES,
        }
        return response
    except InferenceRequestError as exc:
        status = 422 if 400 <= exc.status < 500 else 502
        raise HTTPException(status, exc.detail) from exc
    except Exception as exc:
        raise HTTPException(500, f"prepared video analysis failed: {exc}") from exc
    finally:
        _deactivate_cache_key(cache_key)


@app.post("/v1/live/analyze-window")
async def analyze_live_window(
    video: UploadFile = File(...),
    prompt: str = Form(""),
    quality: int = Form(2),
    max_tokens: int = Form(256),
):
    """Analyze one bounded live window with no persistent media cache.

    The endpoint returns schema-constrained JSON suitable for downstream alarm
    logic. Callers must still debounce/confirm alarms across multiple windows.
    """
    if max_tokens < 32 or max_tokens > MAX_NEW_TOKENS:
        raise HTTPException(400, f"max_tokens must be between 32 and {MAX_NEW_TOKENS}")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(400, "prompt is too long")
    temp_dir = Path(tempfile.mkdtemp(prefix="mage-live-"))
    path = temp_dir / "window.mp4"
    request_started = time.monotonic()
    try:
        _, size = await _save_upload(video, path, MAX_UPLOAD_BYTES)
        info = await asyncio.to_thread(_probe, path)
        _validate_probe(info)
        if info["duration"] > 30:
            raise ValueError("live window must not exceed 30 seconds")
        async with _preprocess_slots:
            bundle, preprocess_seconds, transcoded, normalize_seconds, canvas_count = await asyncio.to_thread(
                _prepare_ephemeral_bundle, path, info["codec"], quality, temp_dir)
        analysis_prompt = (
            "Analyze this surveillance video window. Count visible people and describe only "
            "observable scene/actions/text. Set alarm=true only for visible trespassing, forced "
            "entry, violence, theft, vandalism, fire, or another immediate safety threat. Ordinary "
            "presence, conversation, walking, television footage, and uncertainty are alarm=false. "
            "Keep scene/actions/text extremely brief; visible_text contains at most one important label."
        )
        if prompt.strip():
            analysis_prompt += f" User focus: {prompt.strip()}"
        async with _inference_slots:
            response = await asyncio.to_thread(
                _infer, bundle, analysis_prompt, max_tokens, "input_video", "application/octet-stream",
                LIVE_DECISION_SCHEMA)
        raw = response["choices"][0]["message"].get("content", "")
        if response["choices"][0].get("finish_reason") == "length":
            raise RuntimeError("schema-constrained decision exceeded max_tokens")
        try:
            decision = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"schema-constrained model response was not JSON: {raw!r}") from exc
        response["mage_live"] = {
            **info,
            "upload_bytes": size,
            "persistent_cache": False,
            "preprocess_seconds": preprocess_seconds,
            "normalize_seconds": normalize_seconds,
            "transcoded": transcoded,
            "canvas_count": canvas_count,
            "request_seconds": time.monotonic() - request_started,
            "quality": _quality_settings(quality),
            "decision": decision,
        }
        return response
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except InferenceRequestError as exc:
        status = 422 if 400 <= exc.status < 500 else 502
        raise HTTPException(status, exc.detail) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "live preprocessing timed out") from exc
    except Exception as exc:
        raise HTTPException(500, f"live analysis failed: {exc}") from exc
    finally:
        await video.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


def _validate_live_settings(
    prompt: str, mode: str, interval_seconds: float, min_gap_seconds: float,
    window_seconds: float, sensitivity: float, quality: int, max_tokens: int,
    rtsp_transport: str, max_pending_segments: int, sample_fps: float,
) -> None:
    if not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(400, "invalid prompt")
    if mode not in {"interval", "every_change", "significant", "hybrid"}:
        raise HTTPException(400, "invalid live policy mode")
    if not 1 <= window_seconds <= 30 or not 1 <= interval_seconds <= 3600:
        raise HTTPException(400, "maximum window must be 1..30 s and interval 1..3600 s")
    if not 0 <= min_gap_seconds <= 3600 or not 0 <= sensitivity <= 1:
        raise HTTPException(400, "invalid debounce or sensitivity")
    if quality not in QUALITY_PRESETS or not 1 <= max_tokens <= MAX_NEW_TOKENS:
        raise HTTPException(400, "invalid quality or max_tokens")
    if rtsp_transport not in {"tcp", "udp"}:
        raise HTTPException(400, "invalid RTSP transport")
    if not 1 <= max_pending_segments <= 16:
        raise HTTPException(400, "max_pending_segments must be between 1 and 16")
    if not 1 <= sample_fps <= 30:
        raise HTTPException(400, "sample_fps must be between 1 and 30")


def _create_live_session(
    *, source: str, prompt: str, mode: str, interval_seconds: float,
    min_gap_seconds: float, window_seconds: float, sensitivity: float,
    quality: int, max_tokens: int, rtsp_transport: str, drop_stale: bool,
    max_pending_segments: int, sample_fps: float, camera_mode: bool = False,
    camera_mime_type: str = "",
) -> dict:
    _validate_live_settings(prompt, mode, interval_seconds, min_gap_seconds,
                            window_seconds, sensitivity, quality, max_tokens,
                            rtsp_transport, max_pending_segments, sample_fps)
    with _live_sessions_lock:
        if any(not s.get("finished_at") for s in _live_sessions.values()):
            raise HTTPException(409, "the previous live session is still cleaning up")
    session_id = uuid.uuid4().hex
    session = {
        "id": session_id, "source": source.strip(), "prompt": prompt.strip(),
        "mode": mode, "interval_seconds": interval_seconds,
        "min_gap_seconds": min_gap_seconds, "window_seconds": window_seconds,
        "sensitivity": sensitivity, "quality": quality, "max_tokens": max_tokens,
        "rtsp_transport": rtsp_transport, "status": "starting",
        "drop_stale": drop_stale, "max_pending_segments": max_pending_segments,
        "sample_fps": sample_fps, "pipeline": "native-dcvc-rt",
        "pending_segments": 0, "dropped_segments": 0,
        "created_at": time.time(), "finished_at": None, "processed_segments": 0,
        "results": [], "errors": [], "history_limit": 200,
        "prompt_revision": 1, "prompt_updated_at": time.time(),
        "startup": {"started": time.monotonic(), "phase": "creating"},
        "stop": threading.Event(),
        "camera_mode": camera_mode,
    }
    if camera_mode:
        token = secrets.token_urlsafe(32)
        session.update({
            "camera_mime_type": camera_mime_type or "video/webm",
            "camera_ingest_token": token,
            "camera_queue": asyncio.Queue(maxsize=max(16, CAMERA_INGEST_QUEUE_CHUNKS)),
            "ingest_pending_chunks": 0,
            "ingest_ready": False,
            "camera_connected": False,
        })
        session["ingest_url"] = (
            f"http://127.0.0.1:8080/v1/live/camera-sessions/{session_id}/stream?token={token}")
    thread = threading.Thread(target=_run_live_session, args=(session_id,), daemon=True)
    session["thread"] = thread
    with _live_sessions_lock:
        _live_sessions[session_id] = session
    thread.start()
    return session


def _request_live_stop(session: dict) -> None:
    # Stop may be requested both by the browser and by its closing WebSocket.
    # Once final cleanup has completed, a duplicate request must not resurrect
    # the terminal session as "stopping" and block the next camera run.
    if session.get("finished_at") is not None:
        return
    session["stop"].set()
    if session["status"] not in {"stopped", "error"}:
        session["status"] = "stopping"
    process = session.get("process")
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)


@app.post("/v1/live/sessions")
async def start_live_session(
    source: str = Form(...),
    prompt: str = Form(...),
    mode: str = Form("hybrid"),
    interval_seconds: float = Form(15),
    min_gap_seconds: float = Form(4),
    window_seconds: float = Form(4),
    sensitivity: float = Form(0.7),
    quality: int = Form(2),
    max_tokens: int = Form(128),
    rtsp_transport: str = Form("tcp"),
    drop_stale: bool = Form(True),
    max_pending_segments: int = Form(1),
    sample_fps: float = Form(8),
):
    if not source.strip() or len(source) > 4096:
        raise HTTPException(400, "invalid live source")
    session = _create_live_session(
        source=source.strip(), prompt=prompt, mode=mode, interval_seconds=interval_seconds,
        min_gap_seconds=min_gap_seconds, window_seconds=window_seconds,
        sensitivity=sensitivity, quality=quality, max_tokens=max_tokens,
        rtsp_transport=rtsp_transport, drop_stale=drop_stale,
        max_pending_segments=max_pending_segments, sample_fps=sample_fps)
    return _live_public(session)


@app.post("/v1/live/camera-sessions")
async def start_camera_live_session(
    prompt: str = Form(...),
    mode: str = Form("hybrid"),
    interval_seconds: float = Form(15),
    min_gap_seconds: float = Form(4),
    window_seconds: float = Form(4),
    sensitivity: float = Form(0.7),
    quality: int = Form(2),
    max_tokens: int = Form(128),
    drop_stale: bool = Form(True),
    max_pending_segments: int = Form(1),
    sample_fps: float = Form(8),
    mime_type: str = Form("video/webm"),
):
    if not mime_type.startswith("video/webm"):
        raise HTTPException(400, "browser camera must provide WebM video")
    session = _create_live_session(
        source="camera://browser", prompt=prompt, mode=mode, interval_seconds=interval_seconds,
        min_gap_seconds=min_gap_seconds, window_seconds=window_seconds,
        sensitivity=sensitivity, quality=quality, max_tokens=max_tokens,
        rtsp_transport="tcp", drop_stale=drop_stale,
        max_pending_segments=max_pending_segments, sample_fps=sample_fps,
        camera_mode=True, camera_mime_type=mime_type)
    public = _live_public(session)
    public["camera_ingest_path"] = (
        f"/v1/live/camera-sessions/{session['id']}/ingest?token={session['camera_ingest_token']}")
    return public


@app.get("/v1/live/camera-sessions/{session_id}/stream")
async def stream_camera_media(session_id: str, token: str):
    with _live_sessions_lock:
        session = _live_sessions.get(session_id)
        if (session is None or not session.get("camera_mode")
                or not secrets.compare_digest(token, session.get("camera_ingest_token", ""))):
            raise HTTPException(404, "camera session not found")
        queue = session["camera_queue"]
        session["ingest_ready"] = True
        session["startup"].setdefault("ingest_ready", time.monotonic())
        session["startup"]["phase"] = "receiving_camera"

    async def media_chunks():
        while not session["stop"].is_set() or not queue.empty():
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            with _live_sessions_lock:
                session["ingest_pending_chunks"] = queue.qsize()
                if "first_ingest_dequeued" not in session["startup"]:
                    session["startup"]["first_ingest_dequeued"] = time.monotonic()
                    if "first_canvas_group" not in session["startup"]:
                        session["startup"]["phase"] = "collecting_first_window"
            yield chunk

    return StreamingResponse(media_chunks(), media_type=session["camera_mime_type"],
                             headers={"Cache-Control": "no-store"})


@app.websocket("/v1/live/camera-sessions/{session_id}/ingest")
async def ingest_camera_media(websocket: WebSocket, session_id: str, token: str):
    with _live_sessions_lock:
        session = _live_sessions.get(session_id)
        valid = (session is not None and session.get("camera_mode")
                 and secrets.compare_digest(token, session.get("camera_ingest_token", "")))
    if not valid:
        await websocket.close(code=1008)
        return
    origin = websocket.headers.get("origin", "")
    if origin and origin not in {"http://127.0.0.1:8080", "http://localhost:8080"}:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    with _live_sessions_lock:
        session["camera_connected"] = True
        session["startup"].setdefault("camera_connected", time.monotonic())
        session["startup"]["phase"] = "receiving_camera"
    try:
        while not session["stop"].is_set():
            chunk = await websocket.receive_bytes()
            if not chunk or len(chunk) > CAMERA_MAX_CHUNK_BYTES:
                raise RuntimeError("camera stream chunk is invalid or too large")
            queue = session["camera_queue"]
            while not session["stop"].is_set():
                try:
                    queue.put_nowait(chunk)
                    with _live_sessions_lock:
                        session["ingest_pending_chunks"] = queue.qsize()
                        session["startup"].setdefault("first_camera_chunk", time.monotonic())
                        session["startup"]["ingest_queue_peak"] = max(
                            int(session["startup"].get("ingest_queue_peak", 0)), queue.qsize())
                    break
                except asyncio.QueueFull:
                    with _live_sessions_lock:
                        session["startup"].setdefault("ingest_backpressure", time.monotonic())
                    await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        with _live_sessions_lock:
            session["errors"].append({"timestamp": time.time(), "message": str(exc)[:500]})
    finally:
        with _live_sessions_lock:
            session["camera_connected"] = False
            if not session["stop"].is_set():
                session["errors"].append({"timestamp": time.time(),
                                          "message": "browser camera connection ended"})
                _request_live_stop(session)


@app.get("/v1/live/sessions/{session_id}")
def get_live_session(session_id: str, after_segment: int = -1):
    with _live_sessions_lock:
        session = _live_sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "live session not found")
        public = _live_public(session)
    public["results"] = [r for r in public["results"] if r["segment"] > after_segment]
    return public


@app.get("/v1/live/active")
def get_active_live_session():
    with _live_sessions_lock:
        active = next((s for s in _live_sessions.values()
                       if not s.get("finished_at")
                       and s["status"] in {"starting", "running", "stopping"}), None)
        if active is None:
            return {"active": False}
        return {"active": True, "session": _live_public(active)}


@app.post("/v1/live/sessions/{session_id}/prompt")
def update_live_prompt(session_id: str, prompt: str = Form(...)):
    prompt = prompt.strip()
    if not prompt or len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(400, "invalid prompt")
    with _live_sessions_lock:
        session = _live_sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "live session not found")
        if session["status"] not in {"starting", "running"}:
            raise HTTPException(409, "live session is not active")
        session["prompt"] = prompt
        session["prompt_revision"] = int(session.get("prompt_revision", 0)) + 1
        session["prompt_updated_at"] = time.time()
        _write_live_prompt(session)
        return _live_public(session)


@app.post("/v1/live/sessions/{session_id}/stop")
def stop_live_session(session_id: str):
    with _live_sessions_lock:
        session = _live_sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "live session not found")
        _request_live_stop(session)
        return _live_public(session)
