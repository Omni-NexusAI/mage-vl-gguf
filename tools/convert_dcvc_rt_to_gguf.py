#!/usr/bin/env python3
"""Convert Mage-VL's DCVC-RT intra/inter checkpoints to native GGUF sidecars.

This converter deliberately preserves the original FP32 weights by default.
F16 is an explicit storage conversion; quantization is intentionally out of
scope until the native graph matches the PyTorch bit-cost maps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter


ARCH = "mage_dcvc_rt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("outfile", type=Path)
    parser.add_argument("--component", choices=("intra", "inter"), required=True)
    parser.add_argument("--outtype", choices=("f32", "f16"), default="f16")
    return parser.parse_args()


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "net"):
        if isinstance(obj, dict) and key in obj:
            obj = obj[key]
    if not isinstance(obj, dict):
        raise TypeError(f"{path}: checkpoint does not contain a state dict")
    result = {}
    for name, value in obj.items():
        if not torch.is_tensor(value):
            continue
        clean = name.removeprefix("module.")
        if clean in result:
            raise ValueError(f"duplicate tensor after prefix removal: {clean}")
        result[clean] = value.detach().cpu().contiguous()
    if not result:
        raise ValueError(f"{path}: no tensors found")
    return result


def validate_component(state: dict[str, torch.Tensor], component: str) -> None:
    """Reject a swapped, incomplete, or architecturally incompatible checkpoint."""
    common = {
        "bit_estimator_z.f1.h",
        "bit_estimator_z.f4.b",
    }
    required = common | ({
        "q_scale_enc", "q_scale_dec", "enc.enc_1.adaptor.weight",
        "hyper_enc.0.adaptor.weight", "dec.dec_2.adaptor.weight",
    } if component == "intra" else {
        "q_encoder", "q_decoder", "q_feature", "q_recon",
        "feature_adaptor_i.adaptor.weight", "encoder.conv1.weight",
        "recon_generation_net.head.weight",
    })
    forbidden = {"q_encoder", "feature_adaptor_i.adaptor.weight"} if component == "intra" else {"q_scale_enc", "enc.enc_1.adaptor.weight"}
    missing = sorted(required - state.keys())
    unexpected = sorted(forbidden & state.keys())
    if missing or unexpected:
        raise ValueError(
            f"checkpoint is not a complete DCVC-RT {component} model; "
            f"missing={missing}, incompatible={unexpected}"
        )
    expected_count = 407 if component == "intra" else 341
    if len(state) != expected_count:
        raise ValueError(
            f"unexpected {component} tensor count: {len(state)} != {expected_count}"
        )


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"missing checkpoint: {args.checkpoint}")
    state = load_state_dict(args.checkpoint)
    validate_component(state, args.component)
    args.outfile.parent.mkdir(parents=True, exist_ok=True)

    writer = GGUFWriter(str(args.outfile), ARCH)
    writer.add_name(f"Mage-VL DCVC-RT {args.component}")
    writer.add_description(
        "Native DCVC-RT bit-cost-map network converted from microsoft/Mage-VL"
    )
    writer.add_file_type(1 if args.outtype == "f16" else 0)
    writer.add_string(f"{ARCH}.component", args.component)
    writer.add_string(f"{ARCH}.source", "microsoft/Mage-VL")
    writer.add_string(f"{ARCH}.storage_type", args.outtype)
    writer.add_string(
        f"{ARCH}.source_sha256",
        hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    )
    writer.add_uint32(f"{ARCH}.patch_size", 16)
    writer.add_uint32(f"{ARCH}.qp_count", 64)
    writer.add_float32(f"{ARCH}.gaussian_scale_min", 0.11)
    writer.add_float32(f"{ARCH}.gaussian_scale_max", 16.0)
    # DCVC/src/utils/transforms.py uses ITU-R BT.709 coefficients and full
    # range [0, 1]. Keep this machine-readable contract exact: native runtimes
    # must not silently substitute the more common BT.601 conversion.
    writer.add_string(f"{ARCH}.color_space", "ycbcr_bt709_full")

    manifest = []
    for name in sorted(state):
        source = state[name]
        array = source.numpy()
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"unsupported non-floating tensor {name}: {array.dtype}")
        converted = array.astype(np.float16 if args.outtype == "f16" else np.float32)
        writer.add_tensor(name, converted)
        manifest.append({"name": name, "shape": list(array.shape), "dtype": str(array.dtype)})
        print(f"{name}: {tuple(array.shape)} {array.dtype} -> {converted.dtype}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    manifest_path = args.outfile.with_suffix(args.outfile.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps({
        "component": args.component,
        "source": str(args.checkpoint),
        "source_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "outtype": args.outtype,
        "tensor_count": len(manifest),
        "parameter_count": sum(int(t.numel()) for t in state.values()),
        "tensors": manifest,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
