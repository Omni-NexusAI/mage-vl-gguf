# Docker runtime

The images build a pinned llama.cpp revision, apply the included native
Mage-ViT patch, and expose an OpenAI-compatible multimodal server. Backbone and
vision tensors execute directly from GGUF without conversion back to BF16.

## Requirements and model download

- Linux, Git, and Python 3 with `venv` and `pip`
- Docker Engine with Docker Compose 2.30 or newer
- AMD: host `amdgpu` driver and a Vulkan-capable `/dev/dri/renderD*` node
- NVIDIA: current driver and NVIDIA Container Toolkit

Clone this repository first. Docker applies the included runtime patch to the
pinned llama.cpp source automatically; users do not need a separate fork.
Download a backbone and matching vision projector before starting a service.
Private repositories require access to be granted to your Hugging Face account:

The simplest path is the guided installer. It detects Vulkan/CUDA and VRAM,
selects a hardware profile, downloads the required files, writes `.env` and
starts the service:

```bash
./install.sh
```

Set `MAGE_PROFILE=8|16|24|32` or `MAGE_BACKEND=vulkan|cuda` to override
automatic selection. Manual installation remains available below.

```bash
python3 -m venv .hf-venv
.hf-venv/bin/pip install "huggingface_hub>=0.34"
.hf-venv/bin/hf auth login
.hf-venv/bin/hf download JohnTdi/Mage-VL-GGUF \
  mage-vl-backbone-Q8_0.gguf mage-vit-mmproj-Q8_0.gguf \
  mage-streammind-epfe-Q8_0.gguf mage-streammind-cls-Q8_0.gguf \
  mage-dcvc-rt-intra-F16.gguf mage-dcvc-rt-inter-F16.gguf \
  --local-dir models
cp .env.example .env
```

## AMD / Vulkan

Confirm which render and primary node belong to the intended GPU:

```bash
ls -l /dev/dri/by-path/*-render
stat -c '%g %n' /dev/dri/renderD128 /dev/dri/card0
```

`VULKAN_DEVICE` and `VULKAN_CARD_DEVICE` default to `/dev/dri/renderD128` and
`/dev/dri/card0`. RADV needs both nodes from the same GPU; only that pair is
passed, preventing access to another GPU. Keep the original host names rather
than mapping them to different container paths. Set both numeric groups:

```bash
sed -i "s/^RENDER_GID=.*/RENDER_GID=$(stat -c '%g' /dev/dri/renderD128)/" .env
sed -i "s/^VIDEO_GID=.*/VIDEO_GID=$(stat -c '%g' /dev/dri/card0)/" .env
docker compose --profile vulkan up -d --build --wait vulkan
curl --fail http://localhost:8080/health
```

If you select another GPU, change both device paths and both GIDs. Confirm the
pair through `/dev/dri/by-path`; a mismatched pair can produce
`amdgpu_get_auth failed`. On failure, run
`docker compose --profile vulkan logs vulkan`.

## NVIDIA / CUDA

The first CUDA image build downloads roughly 5 GB of NVIDIA base layers and
compiles a broad set of CUDA architectures; several minutes is normal even on
a fast host. Building the image does not require a physical NVIDIA GPU, but
running it requires a compatible driver and NVIDIA Container Toolkit.

Install the NVIDIA Container Toolkit on the host, then:

```bash
docker compose --profile cuda up -d --build --wait cuda
curl --fail http://localhost:8080/health
```

Set `GGUF_FILE`, `MMPROJ_FILE`, and `MODEL_DIR` in `.env`. To expose one NVIDIA GPU, set
`NVIDIA_VISIBLE_DEVICES` there to its index or stable GPU UUID; the default
`all` exposes every NVIDIA GPU. On failure, run
`docker compose --profile cuda logs cuda`.

## Network exposure

The API binds to `127.0.0.1:8080` by default. This llama-server configuration
has no authentication. Change `HOST_BIND` in `.env` only when LAN access is
required, and put a firewall or authenticated reverse proxy in front of it.
Do not expose the raw port to the Internet.

## Analyze an image

```bash
curl --fail http://localhost:8080/v1/image/analyze \
  -F image=@./image.jpg -F 'prompt=Describe this image.' -F max_tokens=64
```

JPEG and PNG are accepted. Images above the configured pixel budget are
resized automatically.

## Analyze an MP4

The easiest path is to open <http://localhost:8080>, select the file and click
**Analyze video**. The equivalent command-line request is:

```bash
curl --fail http://localhost:8080/v1/video/analyze \
  -F video=@./video.mp4 \
  -F 'prompt=Describe the important events in temporal order.' \
  -F max_tokens=256
```

The gateway sends H.264 and HEVC directly to `codec-video-prep`. AV1, VP9,
MPEG-4 Part 2 and other FFmpeg-readable video streams are converted to H.264
automatically. It then packs MAGECV1, caches the result, and calls native
patched llama.cpp. No separate preprocessing command or Transformers process
is required. Audio tracks are ignored.

## Analyze a continuous stream

Open the browser UI, choose **Live stream**, paste an RTSP/RTMP, direct HTTP/HLS,
localhost or supported page URL such as YouTube, then select **Start live
analysis**. A persistent native C++ path performs FFmpeg decode, DCVC-RT GGUF,
Mage canvas construction and inference without temporary transport MP4 files.
The native StreamMind runner preserves recurrent state and shares each Mage-ViT encoding with the gate
and triggered Qwen response. Timestamped results appear below the player.
The telemetry panel reports delay, p95 real-time factor, queue depth and stale
windows dropped to remain current. Use `tools/live_benchmark.py` for a
repeatable JSON/Markdown report; measured R9700 results are in
[`docs/live-performance-r9700.md`](../docs/live-performance-r9700.md).
