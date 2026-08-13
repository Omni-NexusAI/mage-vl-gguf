#!/usr/bin/env python3
"""GPU-free regression tests for native live configuration and telemetry."""

import importlib.util
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mage_gateway", ROOT / "gateway/mage_gateway.py")
gateway = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(gateway)


def main() -> None:
    session = {
        "source": "rtsp://camera/stream", "prompt": "Describe changes", "mode": "hybrid",
        "sensitivity": 0.7, "sample_fps": 8.0, "window_seconds": 4.0,
        "max_pending_segments": 1, "drop_stale": True, "min_gap_seconds": 4.0,
        "interval_seconds": 12.0, "max_tokens": 64,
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
