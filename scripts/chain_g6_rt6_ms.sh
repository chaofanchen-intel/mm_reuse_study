#!/usr/bin/env bash
# 2026-12-21 多路（受控相位）补 M* 的 realtime + 预热：2 卡计算、3 卡（编码器独占）。视频流 + 预热已在 results/g6-phase-multi*。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export EXP=g6-rt6-phase CONFIGS="0 0,333,667 0,0 0,0,0 0,0,0,0 0,0,0,0,0,0" ARMS="rt+W" SESSIONS=3 LEAD=10
STATE=ms-final-enc0-r4 ALLOWED_GPUS=0,1,2 PORT=18632 scripts/run_g6_phase_multi_cuda.sh
STATE=ms-final-r4 ALLOWED_GPUS=0,1,2 PORT=18633 scripts/run_g6_phase_multi_cuda.sh
