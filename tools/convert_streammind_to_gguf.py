#!/usr/bin/env python3
"""Convert microsoft/Mage-VL StreamMind gate weights to a native GGUF sidecar."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType, quantize
from safetensors import safe_open


ARCH = "mage_streammind"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path, help="Mage-VL directory containing streammind_gate.safetensors")
    p.add_argument("outfile", type=Path)
    p.add_argument("--outtype", choices=("f16", "q8_0"), default="q8_0")
    p.add_argument("--component", choices=("all", "epfe", "classifier"), default="all")
    return p.parse_args()


def tensor_type(name: str, data: np.ndarray, outtype: str):
    if outtype != "q8_0" or data.ndim < 2:
        return data.astype(np.float16, copy=False)
    # Keep tiny, convolutional and SSM parameter matrices in F16. Quantizing
    # the large dense projections captures nearly all size savings while
    # preserving gate boundaries and recurrent-state numerics.
    protected = ("mixer.", "norm", "bias", "embed_tokens", "lm_head")
    if any(part in name for part in protected) or data.shape[-1] % 32:
        return data.astype(np.float16, copy=False)
    return quantize(data.astype(np.float32), GGMLQuantizationType.Q8_0)


def main() -> None:
    args = parse_args()
    source = args.checkpoint / "streammind_gate.safetensors"
    if not source.is_file():
        raise SystemExit(f"missing {source}")
    args.outfile.parent.mkdir(parents=True, exist_ok=True)
    arch = "qwen3" if args.component == "classifier" else ARCH
    writer = GGUFWriter(str(args.outfile), arch)
    writer.add_name("Mage-VL StreamMind proactive streaming gate")
    writer.add_description("Native recurrent event gate converted from microsoft/Mage-VL")
    writer.add_file_type(7 if args.outtype == "q8_0" else 1)
    common = {
        f"{ARCH}.embedding_length": 2560,
        f"{ARCH}.ssm.inner_size": 5120,
        f"{ARCH}.ssm.state_size": 16,
        f"{ARCH}.ssm.conv_kernel": 4,
        f"{ARCH}.ssm.time_step_rank": 160,
        f"{ARCH}.classifier.block_count": 4,
        f"{ARCH}.classifier.feed_forward_length": 12288,
        f"{ARCH}.classifier.attention.head_count": 32,
        f"{ARCH}.classifier.attention.head_count_kv": 8,
        f"{ARCH}.classifier.attention.key_length": 128,
        f"{ARCH}.classifier.context_length": 8192,
    }
    for key, value in common.items():
        writer.add_uint32(key, value)
    writer.add_float32(f"{ARCH}.classifier.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32(f"{ARCH}.gate.default_threshold", 0.5)
    writer.add_string(f"{ARCH}.source", "microsoft/Mage-VL")
    writer.add_string(f"{ARCH}.quantization", args.outtype)

    if args.component == "classifier":
        writer.add_context_length(8192)
        writer.add_embedding_length(2560)
        writer.add_feed_forward_length(12288)
        writer.add_block_count(4)
        writer.add_head_count(32)
        writer.add_head_count_kv(8)
        writer.add_key_length(128)
        writer.add_value_length(128)
        writer.add_rope_dimension_count(128)
        writer.add_rope_freq_base(1_000_000.0)
        writer.add_layer_norm_rms_eps(1e-6)
        writer.add_vocab_size(2)
        writer.add_tokenizer_model("no_vocab")
    elif args.component == "epfe":
        # The EPFE is exposed as an embedding-in/embedding-out recurrent
        # llama.cpp architecture; a two-row dummy vocabulary satisfies the
        # generic model interface but is never used for visual embeddings.
        writer.add_context_length(8192)
        writer.add_embedding_length(2560)
        writer.add_block_count(1)
        writer.add_vocab_size(2)
        writer.add_tokenizer_model("no_vocab")
        writer.add_layer_norm_eps(1e-5)

    def selected(name: str) -> bool:
        is_cls = name.startswith("cls_net.")
        return args.component == "all" or (args.component == "classifier") == is_cls

    def mapped_name(name: str) -> str:
        if args.component == "epfe":
            direct = {
                "pre_net.fc3.weight": "streammind.pre.weight",
                "pre_net.fc3.bias": "streammind.pre.bias",
                "post_net.fc3.weight": "streammind.post.weight",
                "post_net.fc3.bias": "streammind.post.bias",
                "mamba_model.ssms.0.norm.weight": "blk.0.attn_norm.weight",
                "mamba_model.ssms.0.norm.bias": "blk.0.attn_norm.bias",
                "mamba_model.ssms.0.mixer.in_proj.weight": "blk.0.ssm_in.weight",
                "mamba_model.ssms.0.mixer.conv1d.weight": "blk.0.ssm_conv1d.weight",
                "mamba_model.ssms.0.mixer.conv1d.bias": "blk.0.ssm_conv1d.bias",
                "mamba_model.ssms.0.mixer.x_proj.weight": "blk.0.ssm_x.weight",
                "mamba_model.ssms.0.mixer.dt_proj.weight": "blk.0.ssm_dt.weight",
                "mamba_model.ssms.0.mixer.dt_proj.bias": "blk.0.ssm_dt.bias",
                "mamba_model.ssms.0.mixer.A_log": "blk.0.ssm_a",
                "mamba_model.ssms.0.mixer.D": "blk.0.ssm_d",
                "mamba_model.ssms.0.mixer.out_proj.weight": "blk.0.ssm_out.weight",
                "mamba_model.norm_fn.weight": "output_norm.weight",
                "mamba_model.norm_fn.bias": "output_norm.bias",
            }
            if name not in direct:
                raise ValueError(f"unmapped EPFE tensor: {name}")
            return direct[name]
        if args.component != "classifier":
            return name
        name = name.removeprefix("cls_net.cls_model.")
        direct = {
            "model.embed_tokens.weight": "token_embd.weight",
            "model.norm.weight": "output_norm.weight",
            "lm_head.weight": "output.weight",
        }
        if name in direct:
            return direct[name]
        import re
        match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
        if not match:
            raise ValueError(f"unmapped classifier tensor: {name}")
        i, tail = match.groups()
        suffix = {
            "input_layernorm.weight": "attn_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.q_norm.weight": "attn_q_norm.weight",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.k_norm.weight": "attn_k_norm.weight",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.o_proj.weight": "attn_output.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight",
            "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight",
        }[tail]
        return f"blk.{i}.{suffix}"

    with safe_open(source, framework="pt", device="cpu") as handle:
        for name in handle.keys():
            if not selected(name):
                continue
            array = handle.get_tensor(name).float().numpy()
            if args.component == "epfe" and name.endswith("mixer.A_log"):
                # llama.cpp stores the already transformed continuous-time A.
                array = -np.exp(array)
            if args.component == "epfe" and name.endswith("mixer.conv1d.weight"):
                array = array[:, 0, :]
            converted = tensor_type(name, array, args.outtype)
            writer.add_tensor(mapped_name(name), converted, raw_dtype=(
                GGMLQuantizationType.Q8_0 if converted.dtype == np.uint8 else None))
            print(f"{name}: {array.shape} -> {converted.dtype}")
    if args.component == "epfe":
        writer.add_tensor("token_embd.weight", np.zeros((2, 2560), dtype=np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
