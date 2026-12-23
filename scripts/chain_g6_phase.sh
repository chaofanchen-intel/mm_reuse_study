#!/usr/bin/env bash
# 依次跑 vLLM-Omni 2 卡、M* 2 卡计算、M* 3 卡的受控相位多路实验（只用 ALLOWED_GPUS 里的卡；GPU 7 被别人占用）。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
STATE=vo-final ALLOWED_GPUS=4,5 PORT=18600 scripts/run_g6_phase_multi_cuda.sh
STATE=ms-final-enc0-r4 ALLOWED_GPUS=0,1,2 PORT=18601 scripts/run_g6_phase_multi_cuda.sh
STATE=ms-final-r4 ALLOWED_GPUS=0,1,2 PORT=18602 scripts/run_g6_phase_multi_cuda.sh
