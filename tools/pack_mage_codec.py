#!/usr/bin/env python3
"""Pack codec-video-prep canvases into the native llama.cpp Mage container."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image


MAGIC = b"MAGECV1\0"


def block_order(positions: np.ndarray, height: int, width: int) -> np.ndarray:
    patch = 16
    merge = 2
    h, w = height // patch, width // patch
    if positions.shape != (h * w, 3):
        raise ValueError(f"position shape {positions.shape} does not match canvas grid {h}x{w}")
    indices = np.arange(h * w).reshape(1, h, w)
    indices = indices.reshape(1, h // merge, merge, w // merge, merge)
    indices = indices.transpose(0, 1, 3, 2, 4).reshape(-1)
    return positions[indices]


def pack(cache: Path, output: Path) -> None:
    meta = json.loads((cache / "meta.json").read_text())
    source = np.load(cache / "src_patch_position.npy").astype("<i4", copy=False)
    canvas_paths = [cache / name for name in meta["canvas_files"]]
    if len(source) % len(canvas_paths):
        raise ValueError("patch position count is not divisible by canvas count")
    per_canvas = len(source) // len(canvas_paths)

    kept_images, kept_positions = [], []
    for index, path in enumerate(canvas_paths):
        positions = source[index * per_canvas:(index + 1) * per_canvas]
        valid = positions[:, 0] >= 0
        if not valid.any():
            continue
        if not valid.all():
            raise ValueError(f"partially padded canvas is unsupported: {path}")
        with Image.open(path) as image:
            width, height = image.size
        kept_images.append(path.read_bytes())
        kept_positions.append(block_order(positions, height, width))

    if not kept_images or len(kept_images) % 4:
        raise ValueError(f"usable canvas count must be nonzero and divisible by four: {len(kept_images)}")
    positions = np.concatenate(kept_positions).astype("<i4", copy=False)
    fps = float(meta["fps"])

    header = MAGIC + struct.pack("<fIII", fps, len(kept_images), len(positions), 0)
    with output.open("wb") as handle:
        handle.write(header)
        handle.write(positions.tobytes(order="C"))
        for jpeg in kept_images:
            handle.write(struct.pack("<I", len(jpeg)))
            handle.write(jpeg)
    print(json.dumps({
        "output": str(output), "fps": fps, "canvases": len(kept_images),
        "patch_positions": len(positions), "bytes": output.stat().st_size,
    }))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.cache, args.output)


if __name__ == "__main__":
    main()
