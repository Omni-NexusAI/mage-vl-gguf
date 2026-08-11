#!/usr/bin/env python3
"""Single-container MP4 gateway for native Mage-VL llama.cpp inference."""

from __future__ import annotations

import asyncio
import base64
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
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
PREPROCESS_THREADS = int(os.getenv("MAGE_PREPROCESS_THREADS", "0"))
MAX_NEW_TOKENS = int(os.getenv("MAGE_MAX_NEW_TOKENS", "256"))
PREPROCESS_CONCURRENCY = int(os.getenv("MAGE_PREPROCESS_CONCURRENCY", "1"))
CACHE_MAX_BYTES = int(os.getenv("MAGE_CACHE_MAX_GB", "50")) * 1024 * 1024 * 1024
LLAMA_SERVER = os.getenv("MAGE_LLAMA_SERVER", "llama-server")
PACKER = os.getenv("MAGE_PACKER", "/opt/mage/pack_mage_codec.py")

_preprocess_slots = asyncio.Semaphore(PREPROCESS_CONCURRENCY)
_llama_process: subprocess.Popen | None = None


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


def _start_llama() -> subprocess.Popen:
    model = os.getenv("MAGE_MODEL", "/models/mage-vl-backbone-Q8_0.gguf")
    mmproj = os.getenv("MAGE_MMPROJ", "/models/mage-vit-mmproj-Q8_0.gguf")
    ctx = os.getenv("MAGE_CTX_SIZE", "32768")
    command = [
        LLAMA_SERVER, "--model", model, "--mmproj", mmproj,
        "--host", LLAMA_HOST, "--port", str(LLAMA_PORT),
        "--n-gpu-layers", "99", "--ctx-size", ctx,
        "--parallel", "1", "--flash-attn", "on",
        "--no-cache-prompt", "--cache-ram", "0",
    ]
    process = subprocess.Popen(command)
    _wait_llama(process)
    return process


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _llama_process
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _llama_process = _start_llama()
    try:
        yield
    finally:
        if _llama_process and _llama_process.poll() is None:
            _llama_process.terminate()
            try:
                _llama_process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _llama_process.kill()


app = FastAPI(title="Mage-VL native video gateway", lifespan=lifespan)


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
    if info["codec"] not in {"h264", "hevc"}:
        raise ValueError(f"unsupported codec {info['codec']!r}; expected H.264 or HEVC")
    if info["duration"] <= 0 or info["duration"] > MAX_DURATION_SECONDS:
        raise ValueError(f"duration must be within 0..{MAX_DURATION_SECONDS:g} seconds")
    if info["width"] <= 0 or info["height"] <= 0:
        raise ValueError("invalid video dimensions")
    if info["width"] > MAX_WIDTH or info["height"] > MAX_HEIGHT:
        raise ValueError(f"dimensions exceed {MAX_WIDTH}x{MAX_HEIGHT}")


def _cache_key(content_hash: str) -> str:
    config = {
        "format": 1, "max_pixels": MAX_PIXELS,
        "sampled_frames": SAMPLED_FRAMES, "patch": 16,
    }
    raw = content_hash + json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _enforce_cache_limit(keep_key: str) -> None:
    bundles_dir = CACHE_DIR / "bundles"
    assets_dir = CACHE_DIR / "assets"
    entries = []
    total = 0
    for bundle in bundles_dir.glob("*.mcv"):
        key = bundle.stem
        asset = assets_dir / key
        size = bundle.stat().st_size
        if asset.exists():
            size += sum(p.stat().st_size for p in asset.rglob("*") if p.is_file())
        total += size
        entries.append((bundle.stat().st_mtime, key, size, bundle, asset))
    for _, key, size, bundle, asset in sorted(entries):
        if total <= CACHE_MAX_BYTES:
            break
        if key == keep_key:
            continue
        bundle.unlink(missing_ok=True)
        shutil.rmtree(asset, ignore_errors=True)
        total -= size


def _prepare_bundle(video: Path, content_hash: str) -> tuple[Path, bool, float]:
    key = _cache_key(content_hash)
    bundle = CACHE_DIR / "bundles" / f"{key}.mcv"
    lock_path = CACHE_DIR / "locks" / f"{key}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = lock_path.open("w")
    fcntl.flock(lock_handle, fcntl.LOCK_EX)
    if bundle.exists():
        os.utime(bundle, None)
        lock_handle.close()
        return bundle, True, 0.0
    asset = CACHE_DIR / "assets" / key
    bundle.parent.mkdir(parents=True, exist_ok=True)
    asset.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    temp_asset = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=asset.parent))
    temp_bundle = bundle.with_suffix(f".{os.getpid()}.tmp")
    try:
        command = [
            "codec-video-prep", "--video", str(video), "--out_dir", str(temp_asset),
            "--num_sampled_frames", str(SAMPLED_FRAMES),
            "--grouping_mode", "readiness", "--group_size", "32",
            "--images_per_group", "4", "--patch", "16",
            "--max_pixels", str(MAX_PIXELS), "--readiness_sum_threshold", "0",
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
        if asset.exists():
            shutil.rmtree(asset)
        temp_asset.rename(asset)
        temp_bundle.replace(bundle)
        _enforce_cache_limit(key)
    except Exception:
        shutil.rmtree(temp_asset, ignore_errors=True)
        temp_bundle.unlink(missing_ok=True)
        raise
    finally:
        lock_handle.close()
    return bundle, False, time.monotonic() - started


def _infer(media_path: Path, prompt: str, max_tokens: int, media_type: str = "input_video",
           mime_type: str = "application/octet-stream") -> dict:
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
    request = urllib.request.Request(
        _llama_url("/v1/chat/completions"), data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors="replace")) from exc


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
    healthy = _llama_process is not None and _llama_process.poll() is None
    return JSONResponse({"status": "ok" if healthy else "error"}, status_code=200 if healthy else 503)


@app.post("/v1/image/analyze")
async def analyze_image(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    max_tokens: int = Form(MAX_NEW_TOKENS),
):
    if not prompt.strip():
        raise HTTPException(400, "prompt must not be empty")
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
):
    if not prompt.strip():
        raise HTTPException(400, "prompt must not be empty")
    if max_tokens < 1 or max_tokens > MAX_NEW_TOKENS:
        raise HTTPException(400, f"max_tokens must be between 1 and {MAX_NEW_TOKENS}")
    temp_dir = Path(tempfile.mkdtemp(prefix="mage-upload-"))
    path = temp_dir / "input.mp4"
    try:
        content_hash, size = await _save_upload(video, path)
        info = await asyncio.to_thread(_probe, path)
        _validate_probe(info)
        async with _preprocess_slots:
            bundle, cache_hit, preprocess_seconds = await asyncio.to_thread(
                _prepare_bundle, path, content_hash)
        response = await asyncio.to_thread(_infer, bundle, prompt, max_tokens)
        response["mage_video"] = {
            **info, "upload_bytes": size, "cache_hit": cache_hit,
            "preprocess_seconds": preprocess_seconds,
            "canvas_count": sum(1 for _ in (CACHE_DIR / "assets" / _cache_key(content_hash)).glob("canvas_*.*")),
            "max_pixels": MAX_PIXELS, "sampled_frames": SAMPLED_FRAMES,
        }
        return response
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "video preprocessing timed out") from exc
    except Exception as exc:
        raise HTTPException(500, f"video analysis failed: {exc}") from exc
    finally:
        await video.close()
        shutil.rmtree(temp_dir, ignore_errors=True)
