#!/usr/bin/env bash
# 2026-12-21 vLLM-Omni 最终 + realtime V6 + 关压缩：先等装着计时代码的两批跑完，还原干净代码，再测正式数据。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
while pgrep -f "chain_g6_rt6_diag" > /dev/null; do sleep 15; done
F=external/vllm-omni/vllm_omni/entrypoints/openai
cp results/g6-rt6/connection_V6_clean.py $F/realtime/connection.py
cp results/g6-rt6/video_stream_base_clean.py $F/video_stream_base.py
if grep -q _mmdiag $F/realtime/connection.py $F/video_stream_base.py; then echo "还有临时计时代码，停止"; exit 1; fi
echo "已还原干净代码 $(date +%T)"
STATE=vo-final6 EXP=g6-rt6 INSTRS="short long xlong" SESSIONS=3 END=20 ALLOWED_GPUS=4,5 PORT=18630 scripts/run_g6_final_cuda.sh
EXP=g6-rt6-phase STATE=vo-final6 CONFIGS="0 0,333,667 0,0 0,0,0 0,0,0,0 0,0,0,0,0,0" ARMS="vws+W rt+W" SESSIONS=3 LEAD=10 \
  ALLOWED_GPUS=4,5 PORT=18631 scripts/run_g6_phase_multi_cuda.sh
