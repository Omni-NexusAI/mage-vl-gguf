#!/usr/bin/env python3
"""Generate a deterministic DepthConvBlock reference using F16-stored weights."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dcvc-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--native-half", action="store_true")
    args = parser.parse_args()
    # transforms.py imports scipy only for an unrelated YUV420 helper. Keep
    # this fixture generator dependency-light without altering DCVC sources.
    if "scipy" not in sys.modules:
        scipy = types.ModuleType("scipy")
        scipy.ndimage = types.ModuleType("scipy.ndimage")
        scipy.ndimage.zoom = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("unused scipy.zoom"))
        sys.modules["scipy"] = scipy
        sys.modules["scipy.ndimage"] = scipy.ndimage
    sys.path.insert(0, str(args.dcvc_root))
    from src.utils.common import get_state_dict
    sys.path.insert(0, str(args.dcvc_root.parent))
    from dcvc_rt_engine import DMCIBitmap

    torch.set_num_threads(1)
    model = DMCIBitmap().eval()
    state = get_state_dict(str(args.checkpoint))
    # Native baseline stores all parameters as F16. Compare the graph against
    # those exact representable values, while accumulating in FP32 on CPU.
    state = {name: value.half().float() for name, value in state.items()}
    model.load_state_dict(state)
    if args.native_half:
        model.half()
    rng = np.random.default_rng(0xDC0C)
    inp = rng.normal(0.0, 0.2, (1, 192, 8, 8)).astype(np.float32)
    with torch.inference_mode():
        dtype=torch.float16 if args.native_half else torch.float32
        tensor = torch.from_numpy(inp).to(dtype)
        out = model.enc.enc_1(tensor).numpy()
        full_in = rng.uniform(0.0, 1.0, (1, 3, 64, 64)).astype(np.float32)
        full_out = model.enc(torch.from_numpy(full_in).to(dtype), model.q_scale_enc[42:43]).numpy()
        full_unshuffled = F.pixel_unshuffle(torch.from_numpy(full_in).to(dtype), 8).numpy()
        y = torch.from_numpy(full_out)
        y_pad = model.pad_for_y(y)
        z = model.hyper_enc(y_pad)
        z_hat = torch.round(z).clamp(-128, 127)
        hyper_dec0_conv = model.hyper_dec[0].up.conv[0](z_hat)
        hyper_dec0_shuffle = F.pixel_shuffle(hyper_dec0_conv, 2)
        hyper_dec0 = model.hyper_dec[0](z_hat)
        hyper_dec1_conv = model.hyper_dec[1].up.conv[0](hyper_dec0)
        hyper_dec1_shuffle = F.pixel_shuffle(hyper_dec1_conv, 2)
        hyper_dec1 = model.hyper_dec[1](hyper_dec0)
        hyper_dec = model.hyper_dec(z_hat)
        prior_fusion = model.y_prior_fusion(hyper_dec)
        params = prior_fusion[:, :, :y.shape[2], :y.shape[3]].contiguous()
        q_enc, q_dec, scales, means = model.separate_prior(params, False)
        reduced = model.y_spatial_prior_reduction(params)
        masks = model.get_mask_4x(1, y.shape[1], y.shape[2], y.shape[3], y.dtype, y.device)
        y_scaled = y * q_enc
        _, y_q0, y_hat0, s_hat0 = model.process_with_mask(y_scaled, scales, means, masks[0])
        from dcvc_rt_engine import _gaussian_bits
        bits0 = _gaussian_bits(y_q0, s_hat0)
        spatial1 = model.y_spatial_prior(model.y_spatial_prior_adaptor_1(torch.cat((y_hat0, reduced), 1)))
        scales1, means1 = spatial1.chunk(2, 1)
        _, y_q1, y_hat1, s_hat1 = model.process_with_mask(y_scaled, scales1, means1, masks[1])
        bits1 = _gaussian_bits(y_q1, s_hat1)
        y_hat01 = y_hat0 + y_hat1
        spatial2 = model.y_spatial_prior(model.y_spatial_prior_adaptor_2(torch.cat((y_hat01, reduced), 1)))
        scales2, means2 = spatial2.chunk(2, 1)
        _, y_q2, y_hat2, s_hat2 = model.process_with_mask(y_scaled, scales2, means2, masks[2])
        bits2 = _gaussian_bits(y_q2, s_hat2)
        y_hat012 = y_hat01 + y_hat2
        spatial3 = model.y_spatial_prior(model.y_spatial_prior_adaptor_3(torch.cat((y_hat012, reduced), 1)))
        scales3, means3 = spatial3.chunk(2, 1)
        _, y_q3, y_hat3, s_hat3 = model.process_with_mask(y_scaled, scales3, means3, masks[3])
        bits3 = _gaussian_bits(y_q3, s_hat3)
        bitmap, y_hat = model._prior_4x_bits(y, params)
        x_hat = model.dec(y_hat, model.q_scale_dec[42:43]).clamp(0, 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inp.tofile(args.output_dir / "input_f32.bin")
    out.astype(np.float32).tofile(args.output_dir / "output_f32.bin")
    full_in.tofile(args.output_dir / "encoder_input_f32.bin")
    full_unshuffled.astype(np.float32).tofile(args.output_dir / "encoder_unshuffled_input_f32.bin")
    full_out.astype(np.float32).tofile(args.output_dir / "encoder_output_qp42_f32.bin")
    y_pad.numpy().astype(np.float32).tofile(args.output_dir / "y_pad_f32.bin")
    z.numpy().astype(np.float32).tofile(args.output_dir / "hyper_enc_f32.bin")
    z_hat.numpy().astype(np.float32).tofile(args.output_dir / "z_hat_f32.bin")
    hyper_dec0_conv.numpy().astype(np.float32).tofile(args.output_dir / "hyper_dec0_conv_f32.bin")
    hyper_dec0_shuffle.numpy().astype(np.float32).tofile(args.output_dir / "hyper_dec0_shuffle_f32.bin")
    hyper_dec0.numpy().astype(np.float32).tofile(args.output_dir / "hyper_dec0_f32.bin")
    hyper_dec1_conv.numpy().astype(np.float32).tofile(args.output_dir / "hyper_dec1_conv_f32.bin")
    hyper_dec1_shuffle.numpy().astype(np.float32).tofile(args.output_dir / "hyper_dec1_shuffle_f32.bin")
    hyper_dec1.numpy().astype(np.float32).tofile(args.output_dir / "hyper_dec1_f32.bin")
    hyper_dec.numpy().astype(np.float32).tofile(args.output_dir / "hyper_dec_f32.bin")
    prior_fusion.numpy().astype(np.float32).tofile(args.output_dir / "prior_fusion_f32.bin")
    params.numpy().astype(np.float32).tofile(args.output_dir / "params_f32.bin")
    q_enc.numpy().astype(np.float32).tofile(args.output_dir / "q_enc_f32.bin")
    q_dec.numpy().astype(np.float32).tofile(args.output_dir / "q_dec_f32.bin")
    scales.numpy().astype(np.float32).tofile(args.output_dir / "scales_f32.bin")
    means.numpy().astype(np.float32).tofile(args.output_dir / "means_f32.bin")
    reduced.numpy().astype(np.float32).tofile(args.output_dir / "reduced_f32.bin")
    masks[0].numpy().astype(np.float32).tofile(args.output_dir / "mask0_f32.bin")
    y_scaled.numpy().astype(np.float32).tofile(args.output_dir / "y_scaled_f32.bin")
    y_q0.numpy().astype(np.float32).tofile(args.output_dir / "y_q0_f32.bin")
    y_hat0.numpy().astype(np.float32).tofile(args.output_dir / "y_hat0_f32.bin")
    s_hat0.numpy().astype(np.float32).tofile(args.output_dir / "s_hat0_f32.bin")
    bits0.numpy().astype(np.float32).tofile(args.output_dir / "bits0_f32.bin")
    spatial1.numpy().astype(np.float32).tofile(args.output_dir / "spatial1_f32.bin")
    y_hat1.numpy().astype(np.float32).tofile(args.output_dir / "y_hat1_f32.bin")
    y_hat01.numpy().astype(np.float32).tofile(args.output_dir / "y_hat01_f32.bin")
    spatial2.numpy().astype(np.float32).tofile(args.output_dir / "spatial2_f32.bin")
    y_hat2.numpy().astype(np.float32).tofile(args.output_dir / "y_hat2_f32.bin")
    y_hat012.numpy().astype(np.float32).tofile(args.output_dir / "y_hat012_f32.bin")
    spatial3.numpy().astype(np.float32).tofile(args.output_dir / "spatial3_f32.bin")
    y_hat3.numpy().astype(np.float32).tofile(args.output_dir / "y_hat3_f32.bin")
    for index, tensor in enumerate((bits0, bits1, bits2, bits3)):
        tensor.numpy().astype(np.float32).tofile(args.output_dir / f"bits{index}_f32.bin")
    (bits0 + bits1 + bits2 + bits3).sum(1).numpy().astype(np.float32).tofile(
        args.output_dir / "bitmap_rebuilt_f32.bin")
    for index, mask in enumerate(masks):
        mask.numpy().astype(np.float32).tofile(args.output_dir / f"mask{index}_f32.bin")
    bitmap.numpy().astype(np.float32).tofile(args.output_dir / "bitmap_f32.bin")
    y_hat.numpy().astype(np.float32).tofile(args.output_dir / "y_hat_f32.bin")
    x_hat.numpy().astype(np.float32).tofile(args.output_dir / "x_hat_f32.bin")
    (args.output_dir / "metadata.json").write_text(json.dumps({
        "block": "enc.enc_1", "input_nchw": list(inp.shape),
        "output_nchw": list(out.shape), "seed": "0xDC0C",
        "weight_storage": "F16 values expanded to FP32",
        "encoder_input_nchw": list(full_in.shape),
        "encoder_unshuffled_input_nchw": list(full_unshuffled.shape),
        "encoder_output_nchw": list(full_out.shape), "qp": 42,
        "y_pad_nchw": list(y_pad.shape), "hyper_enc_nchw": list(z.shape),
        "hyper_dec_nchw": list(hyper_dec.shape),
        "hyper_dec0_conv_nchw": list(hyper_dec0_conv.shape),
        "hyper_dec0_shuffle_nchw": list(hyper_dec0_shuffle.shape),
        "prior_fusion_nchw": list(prior_fusion.shape),
    }, indent=2) + "\n")
    print(f"DCVC_BLOCK_FIXTURE_OK input={inp.shape} output={out.shape}")


if __name__ == "__main__":
    main()
