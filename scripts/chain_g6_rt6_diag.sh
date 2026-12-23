#!/usr/bin/env bash
# 2026-12-21 realtime 补丁 V6 的拆分（装着临时计时代码时跑）：单路、很长指令、每臂 3 个会话。
#   压缩关（GPU 4,5）：vws+W、rt+W5（只有 V5）、rt+Wdec（V5 + 到达即解码）、rt+W（V6 全部）、rt（V6，不预热）
#   压缩开（GPU 2,3）：vws+W、rt+W5、rt+W
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export EXP=g6-rt6-diag INSTRS=xlong SESSIONS=3 END=20 DIAG=1 VO_SHIM=count STATE=vo-final6
TAG=vo-final6-nocomp ARMS="vws+W rt+W5 rt+Wdec rt+W rt" ALLOWED_GPUS=4,5 PORT=18621 scripts/run_g6_final_cuda.sh > results/g6-rt6/diag-nocomp.log 2>&1 &
TAG=vo-final6-comp WSCOMP=on ARMS="vws+W rt+W5 rt+W" ALLOWED_GPUS=2,3 PORT=18622 scripts/run_g6_final_cuda.sh > results/g6-rt6/diag-comp.log 2>&1 &
wait
