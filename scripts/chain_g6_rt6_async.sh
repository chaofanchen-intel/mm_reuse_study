#!/usr/bin/env bash
# 2026-12-21 A/B：vLLM-Omni 最终（V6 + 关压缩）只把 Thinker 的 async_scheduling 打开，看多路同步时第 2、3 个请求是否还等一整步。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
while pgrep -f chain_g6_rt6_vo.sh > /dev/null; do sleep 15; done
EXP=g6-rt6-async STATE=vo-final6 TAG=vo-final6-async VO_CFG=configs/qwen3omni_vllm_omni_thinker_async.yaml VO_SHIM=count \
  CONFIGS="0 0,0,0 0,333,667" ARMS="vws+W rt+W" SESSIONS=3 LEAD=10 ALLOWED_GPUS=4,5 PORT=18634 scripts/run_g6_phase_multi_cuda.sh
