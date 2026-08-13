#!/usr/bin/env python3
"""Clean-checkpoint regression test for the DCVC-RT GGUF converter."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from gguf import GGUFReader


def field_string(reader: GGUFReader, name: str) -> str:
    field = reader.fields[name]
    return bytes(field.parts[field.data[0]]).decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--intra", type=Path, required=True)
    parser.add_argument("--inter", type=Path, required=True)
    args = parser.parse_args()
    expected = {"intra": (args.intra, 407), "inter": (args.inter, 341)}
    with tempfile.TemporaryDirectory(prefix="mage-dcvc-convert-") as tmp:
        for component, (checkpoint, tensor_count) in expected.items():
            output = Path(tmp) / f"{component}.gguf"
            subprocess.run([
                "python3", str(args.converter), str(checkpoint), str(output),
                "--component", component, "--outtype", "f16",
            ], check=True, stdout=subprocess.DEVNULL)
            reader = GGUFReader(output)
            assert len(reader.tensors) == tensor_count
            assert field_string(reader, "general.architecture") == "mage_dcvc_rt"
            assert field_string(reader, "mage_dcvc_rt.component") == component
            assert field_string(reader, "mage_dcvc_rt.color_space") == "ycbcr_bt709_full"
    print("DCVC_CONVERTER_CLEANROOM_OK intra=407 inter=341 color=BT.709-full")


if __name__ == "__main__":
    main()
