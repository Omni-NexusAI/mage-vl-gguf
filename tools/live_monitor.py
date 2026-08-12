#!/usr/bin/env python3
"""Continuously segment one RTSP/HLS source and call Mage's ephemeral live API."""

import argparse
import json
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def post_window(api: str, path: Path, quality: int) -> dict:
    result = subprocess.run([
        "curl", "--fail-with-body", "--silent", "--show-error", api,
        "-F", f"video=@{path}", "-F", f"quality={quality}", "-F", "max_tokens=256",
    ], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout[-2000:])
    return json.loads(result.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="RTSP/HLS URL; use yt-dlp -g once for YouTube")
    parser.add_argument("--api", default="http://127.0.0.1:8080/v1/live/analyze-window")
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--quality", type=int, default=2)
    parser.add_argument("--transport", choices=("auto", "tcp", "udp"), default="auto")
    args = parser.parse_args()
    if not 2 <= args.window <= 30:
        parser.error("--window must be within 2..30 seconds")

    with tempfile.TemporaryDirectory(prefix="mage-live-monitor-") as raw:
        root = Path(raw)
        pattern = root / "window-%09d.mp4"
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning"]
        if args.source.startswith("rtsp://") and args.transport != "auto":
            command += ["-rtsp_transport", args.transport]
        command += [
            "-i", args.source, "-map", "0:v:0", "-an", "-c", "copy",
            "-f", "segment", "-segment_time", str(args.window),
            "-reset_timestamps", "1", "-segment_format", "mp4", str(pattern),
        ]
        process = subprocess.Popen(command)
        consumed: set[Path] = set()
        try:
            while process.poll() is None:
                files = sorted(root.glob("window-*.mp4"))
                # The newest file is still being written; consume only closed predecessors.
                for path in files[:-1]:
                    if path in consumed:
                        continue
                    started = time.monotonic()
                    try:
                        response = post_window(args.api, path, args.quality)
                        live = response["mage_live"]
                        print(json.dumps({
                            "timestamp": time.time(), "window_seconds": live["duration"],
                            "analysis_seconds": live["request_seconds"],
                            "decision": live["decision"], "timings": response.get("timings", {}),
                        }, ensure_ascii=False), flush=True)
                    except Exception as exc:
                        print(json.dumps({"timestamp": time.time(), "error": str(exc)}), flush=True)
                    finally:
                        consumed.add(path)
                        path.unlink(missing_ok=True)
                time.sleep(0.2)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
