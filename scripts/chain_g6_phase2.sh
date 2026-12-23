#!/usr/bin/env bash
# 第二批：M* 2 卡计算打开 --log-stats（每个请求的节点时间线），再加 4、6 路同步的扩展（三个系统，不开 log-stats）。
cd "$(dirname "${BASH_SOURCE[0]}")/.."
EXP=g6-phase-multi-stats LOGSTATS=1 CONFIGS="0 0,0,0" SESSIONS=2 STATE=ms-final-enc0-r4 ALLOWED_GPUS=0,1,2 PORT=18611 scripts/run_g6_phase_multi_cuda.sh
export EXP=g6-phase-multi-n CONFIGS="0,0,0,0 0,0,0,0,0,0" SESSIONS=3
STATE=vo-final ALLOWED_GPUS=4,5 PORT=18612 scripts/run_g6_phase_multi_cuda.sh
STATE=ms-final-enc0-r4 ALLOWED_GPUS=0,1,2 PORT=18613 scripts/run_g6_phase_multi_cuda.sh
STATE=ms-final-r4 ALLOWED_GPUS=0,1,2 PORT=18614 scripts/run_g6_phase_multi_cuda.sh
