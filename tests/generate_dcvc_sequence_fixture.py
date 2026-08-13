#!/usr/bin/env python3
"""Generate a deterministic stateful DCVC-RT I/P/P sequence fixture."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dcvc-root", type=Path, required=True)
    ap.add_argument("--intra", type=Path, required=True)
    ap.add_argument("--inter", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--dtype", choices=("f16", "f32"), default="f16")
    ap.add_argument("--frames", type=int, default=3)
    args = ap.parse_args()

    scipy = types.ModuleType("scipy")
    scipy.ndimage = types.ModuleType("scipy.ndimage")
    scipy.ndimage.zoom = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("unused scipy.zoom"))
    sys.modules.setdefault("scipy", scipy)
    sys.modules.setdefault("scipy.ndimage", scipy.ndimage)
    sys.path.insert(0, str(args.dcvc_root))
    sys.path.insert(0, str(args.dcvc_root.parent))
    from dcvc_rt_engine import DCVCRTEngine

    torch.set_num_threads(min(64, torch.get_num_threads()))
    engine = DCVCRTEngine(str(args.intra), str(args.inter), device="cpu",
                          half=args.dtype == "f16", intra_period=-1, reset_interval=64)
    rng = np.random.default_rng(0xD0C5EED)
    if args.frames < 1:
        ap.error("--frames must be positive")
    frames = rng.integers(0, 256, (args.frames, 64, 64, 3), dtype=np.uint8)
    engine.reset_sequence(64, 64, 42, 42)
    bitmaps = []
    features = []
    refs = []
    with torch.inference_mode():
        for i, frame in enumerate(frames):
            bitmaps.append(engine.step(i, frame).float().cpu().numpy())
            feature = engine.p_net.dpb[0].feature
            features.append(None if feature is None else feature.float().cpu().numpy())
            ref = engine.p_net.dpb[0].frame
            refs.append(None if ref is None else ref.float().cpu().numpy())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "frames_rgb_u8.npy", frames)
    np.save(args.output_dir / "bitmaps_f32.npy", np.stack(bitmaps).astype(np.float32))
    frames.tofile(args.output_dir / "frames_rgb_u8.bin")
    np.stack(bitmaps).astype(np.float32).tofile(args.output_dir / "bitmaps_f32.bin")
    for i, feature in enumerate(features):
        if feature is not None:
            np.asarray(feature, np.float32).tofile(args.output_dir / f"feature_{i}_f32.bin")
    for i, ref in enumerate(refs):
        if ref is not None:
            np.asarray(ref, np.float32).tofile(args.output_dir / f"ref_{i}_f32.bin")
    (args.output_dir / "metadata.json").write_text(json.dumps({
        "dtype": args.dtype, "seed": "0xD0C5EED", "qp_i": 42, "qp_p": 42,
        "intra_period": -1, "reset_interval": 64,
        "frames_shape": list(frames.shape), "bitmaps_shape": list(np.stack(bitmaps).shape),
    }, indent=2) + "\n")
    print("DCVC_SEQUENCE_FIXTURE_OK", args.dtype, np.stack(bitmaps).shape)


if __name__ == "__main__":
    main()
