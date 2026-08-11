# Docker runtime

The images build the pinned, patched llama.cpp revision and expose its
OpenAI-compatible server. They currently run the Qwen3 language backbone GGUF;
native Mage-ViT execution is not yet implemented in llama.cpp.

## AMD / Vulkan

Copy a GGUF to `models/`, then:

```bash
cp .env.example .env
docker compose --profile vulkan build vulkan
docker compose --profile vulkan up -d vulkan
curl http://localhost:8080/health
```

`VULKAN_DEVICE` defaults to `/dev/dri/renderD128`. This intentionally passes
only one render node into the container, preventing it from taking another GPU.
Confirm the correct node with:

```bash
ls -l /dev/dri/by-path/*-render
```

Change `VULKAN_DEVICE` in `.env` only after matching the PCI address. The
container uses Mesa RADV and needs the host kernel's amdgpu driver.

## NVIDIA / CUDA

Install the NVIDIA Container Toolkit on the host, then:

```bash
cp .env.example .env
docker compose --profile cuda build cuda
docker compose --profile cuda up -d cuda
curl http://localhost:8080/health
```

Set `GGUF_FILE` and `MODEL_DIR` in `.env`. To choose one NVIDIA GPU, set
`CUDA_VISIBLE_DEVICES` for the Compose invocation or add the corresponding
device ID to the service configuration.

## Test a completion

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mage-vl","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32}'
```
