#!/usr/bin/env python3
"""Pack codec-video-prep canvases into the native llama.cpp Mage container."""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image


MAGIC = b"MAGECV1\0"


def block_order(positions: np.ndarray, height: int, width: int) -> np.ndarray:
    patch = 16
    merge = 2
    if height <= 0 or width <= 0 or height % (patch * merge) or width % (patch * merge):
        raise ValueError(
            f"canvas dimensions must be positive and divisible by {patch * merge}: {width}x{height}")
    h, w = height // patch, width // patch
    if positions.shape != (h * w, 3):
        raise ValueError(f"position shape {positions.shape} does not match canvas grid {h}x{w}")
    indices = np.arange(h * w).reshape(1, h, w)
    indices = indices.reshape(1, h // merge, merge, w // merge, merge)
    indices = indices.transpose(0, 1, 3, 2, 4).reshape(-1)
    return positions[indices]


def pack(cache: Path, output: Path) -> None:
    meta_path = cache / "meta.json"
    positions_path = cache / "src_patch_position.npy"
    if not meta_path.is_file() or not positions_path.is_file():
        raise ValueError("codec-video-prep output must contain meta.json and src_patch_position.npy")
    meta = json.loads(meta_path.read_text())
    canvas_names = meta.get("canvas_files")
    if not isinstance(canvas_names, list) or not canvas_names:
        raise ValueError("meta.json canvas_files must be a non-empty list")
    if any(not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts
           for name in canvas_names):
        raise ValueError("canvas_files contains an invalid path")
    source = np.load(positions_path, allow_pickle=False)
    if source.ndim != 2 or source.shape[1] != 3 or not np.issubdtype(source.dtype, np.integer):
        raise ValueError(f"src_patch_position.npy must be an integer Nx3 array, got {source.shape}/{source.dtype}")
    if source.size == 0 or source.size > 16 * 1024 * 1024 * 3:
        raise ValueError(f"invalid patch-position count: {len(source)}")
    if np.any(source < np.iinfo(np.int32).min) or np.any(source > np.iinfo(np.int32).max):
        raise ValueError("patch positions exceed int32 range")
    source = source.astype("<i4", copy=False)
    canvas_paths = [cache / name for name in canvas_names]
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
        if not path.is_file():
            raise ValueError(f"canvas file is missing: {path}")
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        kept_images.append(path.read_bytes())
        kept_positions.append(block_order(positions, height, width))

    # Microsoft's processor drops fully padded canvases independently.  A
    # readiness tail can therefore leave 1-3 usable canvases in the final
    # codec window (for example 33 from an original 9x4 layout).  Spatial 2x2
    # merge requires each canvas' patch count, not the canvas count, / 4.
    if not kept_images:
        raise ValueError("usable canvas count must be nonzero")
    positions = np.concatenate(kept_positions).astype("<i4", copy=False)
    fps = float(meta["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be finite and positive: {fps}")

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
