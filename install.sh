#!/usr/bin/env bash
set -euo pipefail

profile=${MAGE_PROFILE:-auto}
backend=${MAGE_BACKEND:-auto}
model_repo=${MAGE_HF_REPO:-JohnTdi/Mage-VL-GGUF}

fail() { echo "ERROR: $*" >&2; exit 1; }
command -v docker >/dev/null || fail "Docker Engine is required"
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  if command -v sudo >/dev/null && sudo -n docker info >/dev/null 2>&1; then docker_cmd=(sudo docker)
  else fail "Cannot access Docker. Add your user to the docker group or run: sudo -v"; fi
fi
"${docker_cmd[@]}" compose version >/dev/null 2>&1 || fail "Docker Compose 2.30+ is required"
command -v python3 >/dev/null || fail "Python 3 with venv is required"

if [[ $backend == auto ]]; then
  if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then backend=cuda
  elif compgen -G '/dev/dri/renderD*' >/dev/null; then backend=vulkan
  else fail "No NVIDIA CUDA or Vulkan DRM device detected"; fi
fi

vram_gb=0
if [[ $backend == cuda ]]; then
  vram_gb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{printf "%d",$1/1024}')
else
  render=${VULKAN_DEVICE:-$(realpath /dev/dri/by-path/*-render 2>/dev/null | head -1)}
  [[ -n ${render:-} && -e $render ]] || fail "Set VULKAN_DEVICE to the intended renderD node"
  card_link=${render/renderD/card}
  pci_link=$(find /dev/dri/by-path -type l -lname "../$(basename "$render")" -print -quit)
  [[ -n $pci_link ]] && card=$(realpath "${pci_link%-render}-card") || card=${VULKAN_CARD_DEVICE:-/dev/dri/card0}
  vram_file=/sys/class/drm/$(basename "$card")/device/mem_info_vram_total
  [[ -r $vram_file ]] && vram_gb=$(( $(<"$vram_file") / 1024 / 1024 / 1024 ))
fi

if [[ $profile == auto ]]; then
  if (( vram_gb < 12 )); then profile=8; elif (( vram_gb < 24 )); then profile=16; else profile=24; fi
fi
case $profile in
  8) backbone=mage-vl-backbone-Q4_K_M.gguf; vision=mage-vit-mmproj-Q8_0.gguf; ctx=8192; cache=q4_0 ;;
  16) backbone=mage-vl-backbone-Q8_0.gguf; vision=mage-vit-mmproj-Q8_0.gguf; ctx=16384; cache=q8_0 ;;
  24|32) backbone=mage-vl-backbone-Q8_0.gguf; vision=mage-vit-mmproj-F16.gguf; ctx=32768; cache=f16 ;;
  *) fail "MAGE_PROFILE must be auto, 8, 16, 24 or 32" ;;
esac

python3 -m venv .hf-venv
.hf-venv/bin/pip -q install 'huggingface_hub>=0.34'
if ! .hf-venv/bin/hf auth whoami >/dev/null 2>&1; then
  echo "Hugging Face login is required for a private model repository."
  .hf-venv/bin/hf auth login
fi
mkdir -p models cache
.hf-venv/bin/hf download "$model_repo" "$backbone" "$vision" \
  mage-streammind-epfe-Q8_0.gguf mage-streammind-cls-Q8_0.gguf \
  mage-dcvc-rt-intra-F16.gguf mage-dcvc-rt-inter-F16.gguf --local-dir models
cp .env.example .env
sed -i "s/^GGUF_FILE=.*/GGUF_FILE=$backbone/;s/^MMPROJ_FILE=.*/MMPROJ_FILE=$vision/;s/^LLAMA_ARG_CTX_SIZE=.*/LLAMA_ARG_CTX_SIZE=$ctx/;s/^MAGE_CACHE_TYPE_K=.*/MAGE_CACHE_TYPE_K=$cache/;s/^MAGE_CACHE_TYPE_V=.*/MAGE_CACHE_TYPE_V=$cache/" .env
if [[ $backend == vulkan ]]; then
  sed -i "s|^VULKAN_DEVICE=.*|VULKAN_DEVICE=$render|;s|^VULKAN_CARD_DEVICE=.*|VULKAN_CARD_DEVICE=$card|;s/^RENDER_GID=.*/RENDER_GID=$(stat -c %g "$render")/;s/^VIDEO_GID=.*/VIDEO_GID=$(stat -c %g "$card")/" .env
fi
echo "Detected backend=$backend VRAM=${vram_gb}GiB; selected ${profile}GB profile ($backbone + $vision)."
"${docker_cmd[@]}" compose --profile "$backend" up -d --build --wait "$backend"
curl --fail "http://127.0.0.1:$(sed -n 's/^HOST_PORT=//p' .env)/health"
echo "Mage-VL Studio is ready at http://127.0.0.1:$(sed -n 's/^HOST_PORT=//p' .env)"
