#!/usr/bin/env bash
# 2026-12-21：同上的单路代价（含不预热、聊天、换指令前的整段 prefill 会被切成多步），再测 512 的多路同步作敏感性对照。GPU 0、1。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
STATE=vo-final6 TAG=vo-final6-b384 EXP=g6-rt6-b384-single VO_CFG=configs/qwen3omni_vllm_omni_thinker_b384.yaml \
  INSTRS="short xlong" SESSIONS=3 END=20 ALLOWED_GPUS=0,1 PORT=18641 scripts/run_g6_final_cuda.sh
EXP=g6-rt6-b512 STATE=vo-final6 TAG=vo-final6-b512 VO_CFG=configs/qwen3omni_vllm_omni_thinker_b512.yaml VO_SHIM=count \
  CONFIGS="0 0,0,0 0,0,0,0,0,0" ARMS="vws+W" SESSIONS=3 LEAD=10 ALLOWED_GPUS=0,1 PORT=18642 \
  scripts/run_g6_phase_multi_cuda.sh
