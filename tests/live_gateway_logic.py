#!/usr/bin/env python3
"""GPU-free regression tests for native live configuration and telemetry."""

import asyncio
import importlib.util
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mage_gateway", ROOT / "gateway/mage_gateway.py")
gateway = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(gateway)


def main() -> None:
    session = {
        "id": "logic-test",
        "source": "rtsp://camera/stream", "prompt": "Describe changes", "mode": "hybrid",
        "sensitivity": 0.7, "sample_fps": 8.0, "window_seconds": 4.0,
        "max_pending_segments": 1, "drop_stale": True, "min_gap_seconds": 4.0,
        "interval_seconds": 12.0, "max_tokens": 64, "rtsp_transport": "tcp",
    }
    old = tuple(gateway._resolve_live_source for _ in range(1))
    gateway._resolve_live_source = lambda source: source
    original_is_file = Path.is_file
    Path.is_file = lambda self: True
    try:
        command, env = gateway._native_live_process(session)
    finally:
        Path.is_file = original_is_file
        gateway._resolve_live_source = old[0]
    assert command[1] == session["source"]
    assert env["MAGE_SAMPLE_FPS"] == "8.0"
    assert env["MAGE_GROUP_FRAMES"] == "32"
    assert env["MAGE_INTERVAL_GROUPS"] == "3"
    assert env["MAGE_MIN_GAP_GROUPS"] == "1"
    assert env["MAGE_QUEUE_POLICY"] == "latest"
    assert env["MAGE_PROMPT_FILE"].endswith("logic-test.txt")

    camera_session = dict(session)
    camera_session.update({
        "source": "camera://browser",
        "ingest_url": "http://127.0.0.1:8080/v1/live/camera-sessions/test/stream?token=secret",
    })
    gateway._resolve_live_source = lambda source: source
    Path.is_file = lambda self: True
    try:
        camera_command, _ = gateway._native_live_process(camera_session)
    finally:
        Path.is_file = original_is_file
        gateway._resolve_live_source = old[0]
    assert camera_command[1] == camera_session["ingest_url"]
    Path(session["prompt_path"]).unlink(missing_ok=True)
    Path(session["prompt_path"]).with_suffix(".tmp").unlink(missing_ok=True)

    startup_started = time.monotonic() - 2.0
    camera_public = gateway._live_public({
        **session, "id": "camera", "status": "starting", "results": [], "errors": [],
        "history_limit": 10, "created_at": time.time(), "finished_at": None,
        "processed_segments": 0, "pending_segments": 0, "dropped_segments": 0,
        "camera_ingest_token": "secret", "ingest_url": camera_session["ingest_url"],
        "camera_queue": asyncio.Queue(), "ingest_pending_chunks": 0,
        "ingest_ready": False, "camera_connected": False,
        "startup": {"started": startup_started, "phase": "waiting_for_camera",
                    "runtime_switch_started": startup_started,
                    "runtime_switch_finished": startup_started + 0.25,
                    "ingest_queue_peak": 7},
    })
    assert "camera_ingest_token" not in camera_public
    assert "ingest_url" not in camera_public
    assert camera_public["startup"]["phase"] == "waiting_for_camera"
    assert camera_public["startup"]["runtime_switch_seconds"] == 0.25
    assert camera_public["startup"]["ingest_queue_peak"] == 7
    assert "started" not in camera_public["startup"]

    # A late duplicate Stop must not turn a fully cleaned session back into
    # "stopping", otherwise Camera Start remains locked forever.
    terminal = {"status": "stopped", "finished_at": time.time(),
                "stop": threading.Event(), "process": None}
    gateway._request_live_stop(terminal)
    assert terminal["status"] == "stopped"
    assert not terminal["stop"].is_set()
    original_sessions = gateway._live_sessions
    gateway._live_sessions = {"terminal": terminal}
    try:
        assert gateway.get_active_live_session() == {"active": False}
    finally:
        gateway._live_sessions = original_sessions

    meta = {"frames": 32, "source_width": 854, "source_height": 480,
            "source_fps": 25.0, "vision_encode_count": 1,
            "source_start_seconds": 4.0, "source_end_seconds": 8.0}
    record = {"event": "response", "segment": 1, "generation_ms": 400,
              "peak_probability": 0.8, "answer": "A person enters."}
    result = gateway._native_live_result(session, record, meta, [], time.monotonic()-8.2)
    assert result["triggered"] and result["shared_vision_embeddings"]
    assert result["source_duration_seconds"] == 4.0
    assert result["segment_rtf"] == 0.1
    assert 0 <= result["live_delay_seconds"] < 1
    print("LIVE_GATEWAY_LOGIC_OK")


if __name__ == "__main__":
    main()
