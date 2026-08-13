#!/usr/bin/env python3
"""Stateful StreamMind readiness grouping.

This is the incremental equivalent of codec-selector's offline
``build_readiness_groups`` loop.  It deliberately owns no decoder: callers push
one sampled frame and its bit-cost score map at a time and receive a closed
group as soon as the reference readiness condition is satisfied.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from codec_selector.plugins.groupers.readiness import (
    compute_group_readiness_stats_from_blocks,
    precompute_frame_block_scores,
)


@dataclass(frozen=True)
class ReadyGroup:
    frame_ids: tuple[int, ...]
    frames_bgr: tuple[np.ndarray, ...]
    score_maps: tuple[np.ndarray, ...]
    block_scores: tuple[np.ndarray, ...]
    stop_reason: str
    readiness: dict[str, Any]


class IncrementalReadiness:
    """Close codec groups online using the Microsoft reference condition."""

    def __init__(
        self,
        *,
        patch: int = 16,
        images_per_group: int = 4,
        block_size: int = 2,
        min_group_frames: int = 8,
        max_group_frames: int = 64,
        coverage_bins: int = 3,
        threshold: float,
        delta_ratio: float = 0.05,
        eager: bool = False,
    ) -> None:
        if min_group_frames < 4 or max_group_frames < min_group_frames:
            raise ValueError("invalid readiness group limits")
        self.patch = int(patch)
        self.images_per_group = int(images_per_group)
        self.block_size = int(block_size)
        self.min_group_frames = int(min_group_frames)
        self.max_group_frames = int(max_group_frames)
        self.coverage_bins = int(coverage_bins)
        self.threshold = float(threshold)
        self.delta_ratio = float(delta_ratio)
        self.eager = bool(eager)
        self._frame_ids: list[int] = []
        self._frames: list[np.ndarray] = []
        self._scores: list[np.ndarray] = []
        self._blocks: list[np.ndarray] = []
        self._previous_sum: float | None = None
        self._last_ready: tuple[int, dict[str, Any], str] | None = None

    def _stats(self) -> dict[str, Any]:
        h, w = self._scores[0].shape[:2]
        return compute_group_readiness_stats_from_blocks(
            group_block_scores=self._blocks,
            h1=int(h),
            w1=int(w),
            patch=self.patch,
            images_per_group=self.images_per_group,
            coverage_bins_target=self.coverage_bins,
            block_size=self.block_size,
        )

    def push(
        self, frame_id: int, frame_bgr: np.ndarray, score_map: np.ndarray,
    ) -> ReadyGroup | None:
        score = np.asarray(score_map, dtype=np.float32)
        frame = np.asarray(frame_bgr, dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3 or score.ndim != 2:
            raise ValueError("expected BGR HxWx3 frame and HxW score map")
        if frame.shape[:2] != score.shape or (self._scores and score.shape != self._scores[0].shape):
            raise ValueError("frame and readiness score dimensions must remain equal")
        self._frame_ids.append(int(frame_id))
        self._frames.append(frame)
        self._scores.append(score)
        self._blocks.append(precompute_frame_block_scores(
            [score], patch=self.patch, block_size=self.block_size,
        )[0])

        count = len(self._scores)
        if count < self.min_group_frames:
            return None
        stats = self._stats()
        current_sum = float(stats.get("topk_candidate_block_score_sum", 0.0))
        coverage_ok = int(stats.get("selected_time_bins", 0)) >= min(
            self.coverage_bins, self.images_per_group - 1,
        )
        threshold_ok = current_sum >= self.threshold
        if threshold_ok and coverage_ok:
            reason = "readiness_threshold"
            if self._previous_sum is not None:
                gain = (current_sum - self._previous_sum) / max(abs(self._previous_sum), 1e-6)
                if gain < self.delta_ratio:
                    reason = "readiness_threshold_low_gain"
            self._last_ready = (count, stats, reason)
            if self.eager:
                return self._close(count, stats, "readiness_threshold_eager")
            # Match the offline algorithm: it keeps extending after first
            # readiness and closes at low marginal gain, or at the hard bound.
            if reason.endswith("low_gain"):
                return self._close(count, stats, reason)
        self._previous_sum = current_sum
        if count >= self.max_group_frames:
            if self._last_ready is not None:
                end, ready_stats, reason = self._last_ready
                return self._close(end, ready_stats, reason)
            return self._close(count, stats, "max_group_frames")
        return None

    def flush(self) -> ReadyGroup | None:
        if len(self._scores) < 4:
            self.reset()
            return None
        return self._close(len(self._scores), self._stats(), "tail_flush")

    def _close(self, end: int, stats: dict[str, Any], reason: str) -> ReadyGroup:
        group = ReadyGroup(
            tuple(self._frame_ids[:end]), tuple(self._frames[:end]),
            tuple(self._scores[:end]), tuple(self._blocks[:end]), reason, stats,
        )
        tail = list(zip(
            self._frame_ids[end:], self._frames[end:], self._scores[end:], self._blocks[end:],
            strict=True,
        ))
        self.reset()
        for frame_id, frame, score, blocks in tail:
            self._frame_ids.append(frame_id)
            self._frames.append(frame)
            self._scores.append(score)
            self._blocks.append(blocks)
        return group

    def reset(self) -> None:
        self._frame_ids.clear()
        self._frames.clear()
        self._scores.clear()
        self._blocks.clear()
        self._previous_sum = None
        self._last_ready = None
