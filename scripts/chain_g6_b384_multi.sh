#!/usr/bin/env bash
# 2026-12-21：vLLM-Omni 最终（V6 + 关压缩）把每步 token 上限从 32768 降到 384，看多路同时到达时是否变成一个接一个出。GPU 4、5。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
EXP=g6-rt6-b384 STATE=vo-final6 TAG=vo-final6-b384 VO_CFG=configs/qwen3omni_vllm_omni_thinker_b384.yaml VO_SHIM=count \
  CONFIGS="0 0,333,667 0,0 0,0,0 0,0,0,0 0,0,0,0,0,0" ARMS="vws+W rt+W" SESSIONS=3 LEAD=10 ALLOWED_GPUS=4,5 PORT=18640 \
  scripts/run_g6_phase_multi_cuda.sh
