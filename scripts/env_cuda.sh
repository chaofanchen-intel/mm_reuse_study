#!/usr/bin/env bash
# 本机（CUDA）共用环境变量。用法：source scripts/env_cuda.sh
# 模型缓存指向 models/（符号链接到 Inference_Engine_Investigation_Repo/models），HF 缓存格式，离线。
_ENV_CUDA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HUB_CACHE="$_ENV_CUDA_ROOT/models/cache"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
# nvidia-smi 失败时（如 NVML 与驱动版本不匹配）它的报错在 stdout 上，不能当 GPU 名用
_gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)" && _gpu_name="${_gpu_name%%$'\n'*}" || _gpu_name=""
_gpu_arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)" && _gpu_arch="$(sed -n 1p <<< "$_gpu_arch" | tr -d '[:space:]')" || _gpu_arch=""
case "$_gpu_name" in
	*H200*) _machine_default=H200 ;;
	*5880*) _machine_default=5880 ;;
	*) _machine_default="${_gpu_name// /_}" ;;
esac
export MM_MACHINE="${MM_MACHINE:-${_machine_default:-5880}}"
export MM_CUDA_ARCH="${MM_CUDA_ARCH:-${_gpu_arch:-8.9}}"
export MM_PLATFORM=cuda
unset _ENV_CUDA_ROOT _gpu_name _gpu_arch _machine_default
# nsys：本机 PATH 上的 nsys 2022.4 读不了 580 驱动的跟踪，默认用 ~/.local/opt 下的 2026.6.1（2026-12-17 验证可用）
_nsys_new="$HOME/.local/opt/nsys-2026.6.1/opt/nvidia/nsight-systems-cli/2026.6.1/bin/nsys"
[[ -x "$_nsys_new" ]] && export NSYS="${NSYS:-$_nsys_new}"
unset _nsys_new
