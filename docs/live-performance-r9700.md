# Live-stream performance: Radeon AI PRO R9700

Measured on 2026-08-12 with the native Vulkan Q8 backbone + Q8 Mage-ViT,
stateful Q8 StreamMind sidecars, 4-second transport windows and a 48-token
periodic response for every window. Source was a continuously changing
1920×1080, 30 FPS YouTube live news stream. Each row ran for 60 seconds after
model startup. HTTP media was paced against the source clock; partial shutdown
tails were excluded. No segment was dropped.

| Visual profile | Source | Delay p50 | Delay p95 | RTF p50 | RTF p95 | Delay growth | Stable |
|---|---|---:|---:|---:|---:|---:|:---:|
| Fast | 1080p30 | 3.72 s | 4.30 s | 0.57 | 0.57 | 0.57 s | yes |
| Efficient | 1080p30 | 3.81 s | 3.92 s | 0.60 | 0.62 | 0.01 s | yes |
| Balanced | 1080p30 | 3.98 s | 4.03 s | 0.63 | 0.64 | -0.05 s | yes |
| Maximum | 1080p30 | 4.05 s | 4.10 s | 0.65 | 0.66 | -0.02 s | yes |

RTF is processing time divided by window duration; below `1.0` means the
pipeline keeps pace. The UI uses a conservative release criterion of p95 below
`0.8`, no dropped windows and no meaningful upward delay trend. The measured
Maximum profile therefore retained about 34% p95 compute headroom.

This is not a universal 1080p30 guarantee. Codec complexity, prompt length,
generation frequency, GPU driver, power state and scene dynamics affect the
result. Mage-VL does not run the neural graph on all 30 source frames each
second: `codec-video-prep` selects and packs visual evidence into Mage canvases.
The source FPS still affects decoding and selection cost.

Reproduce on another machine:

```bash
python3 tools/live_benchmark.py STREAM_URL --seconds 600 --quality 2 \
  --window 4 --tokens 48 --output my-live-benchmark.json
```

Use at least ten minutes for a release claim. The tool writes raw per-window
data to JSON and a compact Markdown table alongside it.
