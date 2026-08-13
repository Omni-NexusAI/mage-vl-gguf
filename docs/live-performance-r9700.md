# Native DCVC-RT live performance: Radeon AI PRO R9700

Measured on 2026-08-13 with the Docker Vulkan runtime restricted to Vulkan0.
The current live path is entirely native:

`FFmpeg decode -> DCVC-RT GGUF -> Mage canvas -> Q8 Mage-ViT -> persistent Q8 EPFE -> Q8 gate -> Q8 Qwen`

It creates no transport MP4 or MAGECV1 files and does not dequantize GGUF
tensors through Transformers. The same Mage-ViT embeddings feed the gate and
a triggered response.

## DCVC-RT input capacity

Each row contains 96 H.264-decoded source frames and measures native DCVC-RT
plus canvas construction, without Mage-ViT/Qwen generation.

| Input resolution | Total | Throughput | Peak RSS | Real-time source FPS ceiling |
|---|---:|---:|---:|---:|
| 854x480 | 6.712 s | 14.30 fps | 284 MiB | about 14 fps |
| 1280x720 | 15.137 s | 6.34 fps | 470 MiB | about 6 fps |
| 1920x1080 | 61.886 s | 1.55 fps | 898 MiB | about 1.5 fps |

The 16 GiB default therefore downsizes live input to at most 480 pixels high
and analyzes 8 fps. This leaves about 44% DCVC throughput headroom on the
R9700 before Mage-ViT or text generation. A warmed Docker sanity run of a
1080x1920 source downscaled to 270x480 processed 17 sampled frames in 0.787 s.

The first invocation on an empty Vulkan shader cache took about 15-17 seconds
to load and compile the two DCVC graphs. This is one-time cold-start latency,
not recurring window delay. Keep the mounted `/cache` directory to preserve
the shader cache across container restarts.

## User controls

- **Analysis window** sets the source seconds in one decision.
- **Analyzed FPS** sets temporal sampling; default 8 fps.
- `MAGE_DCVC_LIVE_MAX_HEIGHT` in `.env` sets spatial resolution; default 480.
- **Drop stale windows** stays current if generation overloads the pipeline.
- The gate runs before Qwen, so suppressed windows skip text prefill/decode.

There is no automatic per-GPU FPS calibration in this release. Profiles provide
defaults, telemetry reports overload, and the user changes **Analyzed FPS** or
`MAGE_DCVC_LIVE_MAX_HEIGHT`. With stale-window dropping enabled, overload stays
bounded but does not itself lower FPS.

For this R9700 start with 480p/8 fps. Use 720p only around 4-6 analyzed fps.
Native 1080p DCVC is not real-time in this implementation; a 1080p or 4K
source still works because it is downscaled before DCVC.

Performance depends on codec, aspect ratio, prompt, response length, driver,
power state and content. The table is a measured boundary, not a guarantee.
