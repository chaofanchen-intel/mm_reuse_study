#!/usr/bin/env bash
# G6 附：RTX 5880 没有 M* 的 moe_gemm 调优表（服务日志 "kernel table: no moe_gemm ... entry for NVIDIA RTX 5880 Ada Generation; built-in configs"），
# 用 M* 自带的 sweep 工具在一张空闲卡上调出 Qwen3-Omni Thinker（TP2：N=768）的表，写到 configs/kernel_tables/，服务用 MSTAR_KERNEL_TABLES 读取。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
WAIT_HOURS=12; GPU_BUSY_MIB=1000
source scripts/_queue_common.sh
g="$(wait_gpus 1)" || exit 1
log "GPU $g"
cd external/mstar
CUDA_VISIBLE_DEVICES="$g" PYTHONPATH="$PWD" "$ROOT/envs/mstar/bin/python" -m benchmark.kernels.sweep moe_gemm --dtype bfloat16 \
  --shape E=128,N=768,K=2048,top_k=8 --note "Qwen3-Omni-30B-A3B thinker experts, TP2, RTX 5880 Ada" \
  --fresh --out "$ROOT/configs/kernel_tables" --json "$ROOT/results/g6-kernel-sweep/moe_gemm_n768.json"
# ragged_attention（视觉编码器）也试过：候选的输出全是 nan、没有通过参照检查，没有写表（/tmp 日志；结果见 NOTES）
