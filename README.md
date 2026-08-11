# Mage-VL GGUF conversion and local inference

Repeatable conversion files and local-inference instructions for
[`microsoft/Mage-VL`](https://huggingface.co/microsoft/Mage-VL). The released
GGUF weights were validated against the original BF16 checkpoint on image,
video and language benchmarks.

**Model weights:** [JohnTdi/Mage-VL-GGUF on Hugging Face](https://huggingface.co/JohnTdi/Mage-VL-GGUF)

This GitHub repository contains the Docker runtime, patches and launch
instructions. The Hugging Face repository contains the Q4/Q8 backbone and
F16/Q8 vision GGUF artifacts.

## Status

| Component | Status |
|---|---|
| Mage-VL BF16 with Hugging Face Transformers | Working: images and videos |
| Qwen3 language backbone GGUF in llama.cpp | Working: Vulkan, CUDA and CPU |
| Mage-ViT `mmproj` conversion to F16/Q8 | Working and quality-validated |
| Native Mage-ViT image/video inference in upstream llama.cpp | Not implemented yet |

The conversion patch does **not** add the Mage-ViT runtime to llama.cpp. For
complete image/video inference use Transformers. Do not pass the Mage `mmproj`
to an unrelated projector implementation.

## Released variants

| File | Approximate size | Recommended use |
|---|---:|---|
| `mage-vl-backbone-Q8_0.gguf` | 4.69 GB | Best quality GGUF backbone |
| `mage-vl-backbone-Q4_K_M.gguf` | 2.72 GB | Smaller and faster generation |
| `mage-vit-mmproj-Q8_0.gguf` | 353 MB | Compact vision weights |
| `mage-vit-mmproj-F16.gguf` | 661 MB | Maximum vision fidelity |

Weights are intentionally not stored in Git. All four release artifacts are in
the private [JohnTdi/Mage-VL-GGUF](https://huggingface.co/JohnTdi/Mage-VL-GGUF)
model repository.

## Docker: llama.cpp server

The included images compile a pinned llama.cpp revision and all native runtime
dependencies. They run the Qwen3 backbone only. The conversion patch is not
part of the runtime image and does not add a Mage-ViT runtime.

Requirements: Linux, Git, Python 3 with `venv` and `pip`, Docker Engine, and
Docker Compose 2.30 or newer. First download one working language-backbone
file. While the repositories are private, your Hugging Face account must be
granted access:

```bash
python3 -m venv .hf-venv
.hf-venv/bin/pip install "huggingface_hub>=0.34"
.hf-venv/bin/hf auth login
.hf-venv/bin/hf download JohnTdi/Mage-VL-GGUF \
  mage-vl-backbone-Q8_0.gguf --local-dir models

cp .env.example .env
# Match the supplementary group to the selected render node on this host.
sed -i "s/^RENDER_GID=.*/RENDER_GID=$(stat -c '%g' /dev/dri/renderD128)/" .env
docker compose --profile vulkan up -d --build --wait vulkan
curl --fail http://localhost:8080/health
```

The API binds to `127.0.0.1` by default because llama-server has no
authentication in this configuration. To expose it deliberately, set
`HOST_BIND` in `.env` and protect it with a firewall or authenticated reverse
proxy. Never forward the raw port directly to the Internet.

The default configuration exposes only `/dev/dri/renderD128` to the container,
so another Vulkan GPU is not visible. Verify that node against its PCI address
before first use. If you change `VULKAN_DEVICE`, derive `RENDER_GID` from that
same node. An NVIDIA image is available with `--profile cuda`; it needs the
NVIDIA Container Toolkit. See [docker/README.md](docker/README.md).

This server currently exposes the language backbone. It does not make the Mage
vision projector executable in llama.cpp; use the Transformers path below for
images and videos.

## Full image/video inference: ROCm

Tested with Python 3.12 and AMD's PyTorch 2.9.1 build for ROCm 7.2.1. The exact
clean-room installation used on Ubuntu 24.04 is below. For another ROCm release,
select matching wheels from the [official AMD instructions](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install torch==2.9.1 torchvision==0.24.0 \
  -f https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/
pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
hf download microsoft/Mage-VL --local-dir models/Mage-VL
```

Apply the optional R9700 optimization after checking it applies cleanly:

```bash
patch --dry-run -p1 -d models/Mage-VL < patches/mage-vl-rocm-fast.patch
patch -p1 -d models/Mage-VL < patches/mage-vl-rocm-fast.patch
```

Run an image:

```bash
python models/Mage-VL/inference.py \
  --mode offline \
  --model models/Mage-VL \
  --device cuda:0 \
  --image image.jpg \
  --question "Describe the image."
```

Run codec-native video tc32:

```bash
export ONLINE_CODEC_CACHE_DIR="$PWD/cache/codec-video-prep-0.2.5"
python models/Mage-VL/inference.py \
  --mode offline \
  --model models/Mage-VL \
  --device cuda:0 \
  --video video.mp4 \
  --video-backend codec \
  --codec-engine traditional \
  --num-frames 32 \
  --question "Describe the important events in temporal order."
```

`codec-video-prep>=0.2.5` is mandatory. Version 0.2.0 generated incompatible
canvases and reduced Video-MME accuracy from about 64% to about 40%. Use a new
cache directory after every incompatible preprocessor upgrade. The traditional
codec-native path requires H.264 or HEVC input and the `cv-preinfer` executable
installed by `codec-video-prep`; activate the venv so it is on `PATH`. MPEG-4
Part 2 (`mp4v`) is not supported by this path—transcode it or use `--video-backend frames`.

On a multi-GPU ROCm host, PyTorch still spells HIP devices as `cuda:N`. Pin by
PCI address when Vulkan and ROCm enumerate cards differently.

## CUDA suggestion

The official Transformers path is also the recommended NVIDIA path. Install a
PyTorch CUDA build matching the host driver, then use the same commands:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Example only: choose the CUDA wheel index recommended by pytorch.org.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
hf download microsoft/Mage-VL --local-dir models/Mage-VL
python models/Mage-VL/inference.py --mode offline --model models/Mage-VL \
  --image image.jpg --question "Describe the image."
```

For supported NVIDIA cards, BF16 plus SDPA/Flash Attention is recommended.
Select a card for Transformers with `CUDA_VISIBLE_DEVICES=0`. For the Docker
service, set `NVIDIA_VISIBLE_DEVICES` in `.env` to an index or GPU UUID. The
AMD-specific patch is optional on CUDA; benchmark both implementations before
using it.

## Convert to GGUF

The patch targets llama.cpp commit
`a52077c4cabb4f3c0298329c9d2dd1324d5604cb`. A different revision may require
manual conflict resolution. Run this block from the root of the cloned
`mage-vl-gguf` repository; it creates `llama.cpp/` beneath it.

Use a separate converter venv. Its pinned requirements install CPU PyTorch and
must not replace the ROCm/CUDA environment used for inference.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout a52077c4cabb4f3c0298329c9d2dd1324d5604cb
git apply ../patches/llama.cpp-mage-conversion.patch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/requirements-convert_hf_to_gguf.txt

python convert_hf_to_gguf.py ../models/Mage-VL \
  --outfile ../mage-vl-backbone-BF16.gguf --outtype bf16
python convert_hf_to_gguf.py ../models/Mage-VL \
  --mmproj --outfile ../mage-vit-mmproj-F16.gguf --outtype f16
python convert_hf_to_gguf.py ../models/Mage-VL \
  --mmproj --outfile ../mage-vit-mmproj-Q8_0.gguf --outtype q8_0
```

Build llama.cpp and quantize the language backbone:

```bash
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
build/bin/llama-quantize ../mage-vl-backbone-BF16.gguf \
  ../mage-vl-backbone-Q8_0.gguf Q8_0
build/bin/llama-quantize ../mage-vl-backbone-BF16.gguf \
  ../mage-vl-backbone-Q4_K_M.gguf Q4_K_M
```

## llama.cpp backbone performance

Radeon AI PRO R9700, Vulkan, llama.cpp `a52077c`, batch 2048, ubatch 512,
Flash Attention enabled:

| Backbone | pp1024 | tg128 |
|---|---:|---:|
| BF16 | 1,380 tok/s | 70.84 tok/s |
| Q8_0 | 5,751 tok/s | 118.03 tok/s |
| Q4_K_M | 5,482 tok/s | 178.41 tok/s |

These figures measure the Qwen3 language backbone, not codec preprocessing or
Mage-ViT. Quality validation used the complete MMBench EN dev set (4,329
records), Video-MME tc32 without subtitles (2,700 questions), WikiText-2 and a
nine-image numerical vision comparison. Q8 + vision Q8 scored 84.36% MMBench
CircularEval and 63.33% Video-MME, versus 84.19% measured and 64.00% published
for BF16. Multimodal quality tests dequantized the GGUF tensors into the
official Transformers model and ran in BF16 on ROCm; they were not executed by
a native llama.cpp Mage-ViT graph. The Hugging Face model card contains the
protocol summary and checksums.

## Clean-room sanity result

The published files were retested from an empty directory on 2026-08-11. Both
Docker/Vulkan backbone variants passed 10/10 deterministic text checks. The
official Transformers runtime then loaded GGUF tensors and passed 10 images plus
10 H.264 videos for each configuration: BF16, Q8+vision Q8, Q4+vision Q8 and
Q8+vision F16 (80/80 semantic checks). The patched R9700 loader reduced a single
fresh image run from a projected 9–10 minute `device_map=auto` load to 8.5 s
end-to-end; subsequent image generation took about 0.27 s and tc32 video about
1.73 s. These are sanity fixtures, not substitutes for MMBench or Video-MME.

## License and upstream projects

Mage-VL is Apache-2.0 licensed. llama.cpp is MIT licensed. This repository
contains integration patches and documentation; the upstream licenses continue
to apply to their respective code and model artifacts.
