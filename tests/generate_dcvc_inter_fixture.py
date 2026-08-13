#!/usr/bin/env python3
"""Generate deterministic F16-stored DMC P-frame intermediate references."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--dcvc-root",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--native-half",action="store_true",
                    help="execute the reference network in FP16, matching Mage's production default")
    ap.add_argument("--frames-npy",type=Path,
                    help="optional RGB uint8 sequence; use frame 0 as reference and frame 1 as current")
    ap.add_argument("--qp",type=int,default=42)
    ap.add_argument("--ref-f32-bin",type=Path,
                    help="optional reconstructed YCbCr reference tensor [1,3,64,64]")
    args=ap.parse_args()
    scipy=types.ModuleType("scipy");scipy.ndimage=types.ModuleType("scipy.ndimage")
    sys.modules.setdefault("scipy",scipy);sys.modules.setdefault("scipy.ndimage",scipy.ndimage)
    sys.path.insert(0,str(args.dcvc_root));sys.path.insert(0,str(args.dcvc_root.parent))
    from dcvc_rt_engine import DMCBitmap
    from src.utils.common import get_state_dict
    torch.set_num_threads(1)
    model=DMCBitmap().eval()
    state={k:v.half().float() for k,v in get_state_dict(str(args.checkpoint)).items()}
    model.load_state_dict(state)
    if args.native_half:model.half()
    dtype=torch.float16 if args.native_half else torch.float32
    rng=np.random.default_rng(0xD1C0)
    if args.frames_npy:
        from src.utils.transforms import rgb2ycbcr
        frames=np.load(args.frames_npy)
        ref=rgb2ycbcr(torch.from_numpy(frames[0]).permute(2,0,1).unsqueeze(0).float()/255).numpy()
        curr=rgb2ycbcr(torch.from_numpy(frames[1]).permute(2,0,1).unsqueeze(0).float()/255).numpy()
    else:
        ref=rng.uniform(0,1,(1,3,64,64)).astype(np.float32)
        curr=rng.uniform(0,1,(1,3,64,64)).astype(np.float32)
    if args.ref_f32_bin:
        ref=np.fromfile(args.ref_f32_bin,dtype=np.float32).reshape(1,3,64,64)
    qp=args.qp
    with torch.inference_mode():
        model.clear_dpb();model.add_ref_frame(None,torch.from_numpy(ref).to(dtype))
        feature=model.apply_feature_adaptor()
        ctx,ctx_t=model.feature_extractor(feature,model.q_feature[qp:qp+1])
        y=model.encoder(torch.from_numpy(curr).to(dtype),ctx,model.q_encoder[qp:qp+1])
        z=model.hyper_encoder(model.pad_for_y(y));z_hat=torch.round(z).clamp(-128,127)
        hierarchical=model.hyper_decoder(z_hat)
        temporal=model.temporal_prior_encoder(ctx_t)
        params=model.y_prior_fusion(torch.cat((hierarchical[:,:,:temporal.shape[2],:temporal.shape[3]],temporal),1))
        bitmap,y_hat=model._prior_2x_bits(y,params)
        y_scaled,q_dec,scales0,means0=model.separate_prior_for_video_encoding(params,y)
        masks=model.get_mask_2x(1,y.shape[1],y.shape[2],y.shape[3],y.dtype,y.device)
        _,yq0,yh0,sh0=model.process_with_mask(y_scaled,scales0,means0,masks[0])
        spatial=model.y_spatial_prior(torch.cat((yh0,params),1));scales1,means1=spatial.chunk(2,1)
        _,yq1,yh1,sh1=model.process_with_mask(y_scaled,scales1,means1,masks[1])
        decoded=model.decoder(y_hat,ctx,model.q_decoder[qp:qp+1])
        reconstructed=model.recon_generation_net(decoded,model.q_recon[qp:qp+1])
    args.output_dir.mkdir(parents=True,exist_ok=True)
    values={"ref":ref,"curr":curr,"feature":feature.numpy(),"ctx":ctx.numpy(),"ctx_t":ctx_t.numpy(),
        "y":y.numpy(),"z":z.numpy(),"z_hat":z_hat.numpy(),"hierarchical":hierarchical.numpy(),
        "temporal":temporal.numpy(),"params":params.numpy(),
        "bitmap":bitmap.numpy(),"y_hat":y_hat.numpy(),"decoded":decoded.numpy(),"reconstructed":reconstructed.numpy(),"y_scaled":y_scaled.numpy(),
        "q_dec":q_dec.numpy(),"mask0":masks[0].numpy(),"mask1":masks[1].numpy(),"yh0":yh0.numpy(),
        "spatial":spatial.numpy(),"yh1":yh1.numpy(),"sh0":sh0.numpy(),"sh1":sh1.numpy(),
        "yq0":yq0.numpy(),"yq1":yq1.numpy()}
    # Preserve native dtype bit patterns for discontinuous-rounding diagnostics.
    for name,tensor in {"y_native":y,"params_native":params,"yh0_native":yh0}.items():
        tensor.detach().cpu().contiguous().numpy().tofile(args.output_dir/f"{name}.bin")
    for name,value in values.items():np.asarray(value,dtype=np.float32).tofile(args.output_dir/f"{name}_f32.bin")
    (args.output_dir/"metadata.json").write_text(json.dumps({"compute_dtype":str(dtype),
        "shapes":{k:list(v.shape) for k,v in values.items()}},indent=2)+"\n")
    print("DCVC_INTER_FIXTURE_OK",json.dumps({k:list(v.shape) for k,v in values.items()}))


if __name__=="__main__":main()
