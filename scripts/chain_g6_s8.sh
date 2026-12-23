#!/usr/bin/env bash
# 2026-12-21：vLLM-Omni 最终（V6 + 关压缩）并发上限 max_num_seqs 8，4 / 6 路同时到达；每步 token 上限 32768（默认）与 384 各一轮。GPU 2、3。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for b in 32768 384; do
  EXP=g6-rt6-s8 STATE=vo-final6 TAG=vo-final6-s8-b$b VO_CFG=configs/qwen3omni_vllm_omni_thinker_s8_b$b.yaml VO_SHIM=count \
    CONFIGS="0 0,0,0 0,0,0,0 0,0,0,0,0,0" ARMS="vws+W" SESSIONS=3 LEAD=10 ALLOWED_GPUS=2,3 PORT=1865${b: -1} \
    scripts/run_g6_phase_multi_cuda.sh
done
