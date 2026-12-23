#!/usr/bin/env bash
# 2026-12-21 多路机制（装着临时计时代码时跑）：vLLM-Omni 最终 + V6，3 路同步 / 错开，每个请求的会话层时间戳 + 引擎进调度时刻。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
while pgrep -f chain_g6_rt6_diag.sh > /dev/null; do sleep 10; done
EXP=g6-rt6-multidiag STATE=vo-final6 TAG=vo-final6 DIAG=1 VO_SHIM=count CONFIGS="0,0,0 0,333,667" ARMS="vws+W rt+W" SESSIONS=2 LEAD=10 \
  ALLOWED_GPUS=4,5 PORT=18623 scripts/run_g6_phase_multi_cuda.sh
