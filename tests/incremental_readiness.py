#!/usr/bin/env python3
"""Compare online readiness group boundaries with the offline reference."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from codec_selector.core.config import BitcostReadinessConfig
from codec_selector.plugins.groupers.readiness import (
    build_readiness_groups,
    precompute_frame_block_scores,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from incremental_readiness import IncrementalReadiness  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(1234)
    scores = [rng.random((128, 128), dtype=np.float32) * (1 + i / 20) for i in range(48)]
    frames = [np.zeros((128, 128, 3), dtype=np.uint8) for _ in scores]
    blocks = precompute_frame_block_scores(scores, patch=16, block_size=2)
    cfg = BitcostReadinessConfig(
        video="unused", out_dir="unused", patch=16, images_per_group=4,
        min_group_frames=8, max_group_frames=16, readiness_coverage_bins=3,
        readiness_delta_ratio=0.05,
    )
    threshold = 120.0
    expected = build_readiness_groups(
        list(range(len(scores))), scores, cfg, threshold, 8, 16, blocks,
    )
    online = IncrementalReadiness(
        patch=16, images_per_group=4, min_group_frames=8, max_group_frames=16,
        coverage_bins=3, threshold=threshold,
    )
    got = []
    for index, (frame, score) in enumerate(zip(frames, scores, strict=True)):
        if group := online.push(index, frame, score):
            got.append(group)
    if group := online.flush():
        got.append(group)
    expected_bounds = [(item.start, item.end) for item in expected]
    cursor = 0
    got_bounds = []
    for item in got:
        got_bounds.append((cursor, cursor + len(item.frame_ids)))
        cursor += len(item.frame_ids)
    if got_bounds != expected_bounds:
        raise AssertionError(f"online {got_bounds} != offline {expected_bounds}")
    print(f"PASS: {got_bounds}")


if __name__ == "__main__":
    main()
