# Mage-VL GGUF conversion and local inference

Reproducible conversion files and local-inference instructions for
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

The included images compile the pinned llama.cpp revision and all native
runtime dependencies. Put a backbone GGUF in `models/`, then start the Vulkan
server:

```bash
cp .env.example .env
docker compose --profile vulkan build vulkan
docker compose --profile vulkan up -d vulkan
curl http://localhost:8080/health
```

The default configuration exposes only `/dev/dri/renderD128` to the container,
so another Vulkan GPU is not visible. Verify that node against its PCI address
before first use. An NVIDIA image is available with `--profile cuda`; it needs
the NVIDIA Container Toolkit on the host. See [docker/README.md](docker/README.md).

This server currently exposes the language backbone. It does not make the Mage
vision projector executable in llama.cpp; use the Transformers path below for
images and videos.

## Full image/video inference: ROCm

Requirements: Python 3.12, PyTorch 2.9 or newer built for the installed ROCm,
and an AMD GPU supported by ROCm.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Install the correct PyTorch ROCm wheel for your system first.
pip install -r requirements.txt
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
  --image image.jpg \
  --question "Describe the image."
```

Run codec-native video tc32:

```bash
export ONLINE_CODEC_CACHE_DIR="$PWD/cache/codec-video-prep-0.2.5"
python models/Mage-VL/inference.py \
  --mode offline \
  --model models/Mage-VL \
  --video video.mp4 \
  --video-backend codec \
  --codec-engine traditional \
  --num-frames 32 \
  --question "Describe the important events in temporal order."
```

`codec-video-prep>=0.2.5` is mandatory. Version 0.2.0 generated incompatible
canvases and reduced Video-MME accuracy from about 64% to about 40%. Use a new
cache directory after every incompatible preprocessor upgrade.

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
Select a card with `CUDA_VISIBLE_DEVICES=0`. The AMD-specific patch is optional
on CUDA; benchmark both patched and original patch embedding before using it.

## Convert to GGUF

The patch targets llama.cpp commit
`a52077c4cabb4f3c0298329c9d2dd1324d5604cb`. A different revision may require
manual conflict resolution.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout a52077c4cabb4f3c0298329c9d2dd1324d5604cb
git apply ../patches/llama.cpp-mage-conversion.patch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python convert_hf_to_gguf.py ../models/Mage-VL \
  --outfile ../mage-vl-backbone-BF16.gguf --outtype bf16
python convert_hf_to_gguf.py ../models/Mage-VL \
  --mmproj --outfile ../mage-vit-mmproj-F16.gguf --outtype f16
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
for BF16. The full protocol and tables are included in the Hugging Face model
card.

## License and upstream projects

Mage-VL is Apache-2.0 licensed. llama.cpp is MIT licensed. This repository
contains integration patches and documentation; the upstream licenses continue
to apply to their respective code and model artifacts.
