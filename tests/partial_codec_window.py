#!/usr/bin/env python3
"""Regression test for readiness tails with 1-3 usable final canvases."""

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pack_mage_codec import MAGIC, pack  # noqa: E402


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mage-partial-window-") as tmp:
        cache = Path(tmp) / "cache"
        cache.mkdir()
        names = []
        for index in range(36):
            name = f"canvas_{index:03d}.jpg"
            Image.new("RGB", (32, 32), (index, 255-index, index//2)).save(cache/name)
            names.append(name)
        # Four 16x16 patches per canvas. Canvases 33-35 are official-style
        # fully padded tails; canvas 32 remains usable.
        positions = np.empty((36*4, 3), dtype=np.int32)
        for canvas in range(36):
            for patch in range(4):
                positions[canvas*4+patch] = (
                    -1 if canvas >= 33 else canvas, patch//2, patch%2)
        np.save(cache/"src_patch_position.npy", positions, allow_pickle=False)
        (cache/"meta.json").write_text(json.dumps({
            "fps": 25.0, "canvas_files": names,
        }))
        output = Path(tmp)/"partial.mcv"
        pack(cache, output)
        raw = output.read_bytes()
        assert raw[:8] == MAGIC
        fps, canvases, patches, reserved = struct.unpack_from("<fIII", raw, 8)
        assert fps == 25.0 and canvases == 33 and patches == 132 and reserved == 0
        print("PARTIAL_CODEC_WINDOW_OK canvases=33 patches=132")


if __name__ == "__main__":
    main()
