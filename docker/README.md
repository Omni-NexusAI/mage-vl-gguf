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

```bash
python3 -m venv .hf-venv
.hf-venv/bin/pip install "huggingface_hub>=0.34"
.hf-venv/bin/hf auth login
.hf-venv/bin/hf download JohnTdi/Mage-VL-GGUF \
  mage-vl-backbone-Q8_0.gguf mage-vit-mmproj-Q8_0.gguf --local-dir models
cp .env.example .env
```

## AMD / Vulkan

Confirm which host render node belongs to the intended GPU:

```bash
ls -l /dev/dri/by-path/*-render
stat -c '%g %n' /dev/dri/renderD128
```

`VULKAN_DEVICE` defaults to `/dev/dri/renderD128`. This intentionally passes
only one render node into the container, preventing it from taking another GPU.
Set `VULKAN_DEVICE` in `.env` to that node. Set `RENDER_GID` to the numeric group
printed by `stat`; this gives the non-root container permission to open it:

```bash
sed -i "s/^RENDER_GID=.*/RENDER_GID=$(stat -c '%g' /dev/dri/renderD128)/" .env
docker compose --profile vulkan up -d --build --wait vulkan
curl --fail http://localhost:8080/health
```

If you select a node other than `renderD128`, change both the `VULKAN_DEVICE`
value and the path used by `stat`. Only that one host node is passed into the
container. On failure, run `docker compose --profile vulkan logs vulkan`.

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

## Test a text completion

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mage-vl","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32}'
```

## Test an image

From the repository root:

```bash
python3 examples/image_request.py ./your-image.jpg "Describe this image."
```

This sends an OpenAI-compatible `image_url` data URI to the already loaded
server. A successful text-only completion does not verify Mage-ViT, so use this
image check after every new installation.
