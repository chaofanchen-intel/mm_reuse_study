#!/usr/bin/env bash
# G6 第七轮（2026-12-22）：报告改为“最终最优形式”后补齐 M* 合并节点（F3）的全部数据，同一组卡依次跑。
#   A 单路全接口（视频流 / realtime ±预热、聊天 × 短 / 长 / 很长指令），三种 M* 部署同日：
#       ms-fused 合并节点·2 卡（mstar_fused_pcie.yaml + MSTAR_FUSE_VISION=1）
#       ms-enc0  两节点·2 卡（mstar_final_enc0_pcie.yaml）
#       ms-3c    两节点·3 卡，编码器独占第 3 卡（mstar_final_pcie.yaml）
#     → results/g6-final7
#   B 多路：合并节点 realtime + 预热全部相位、视频流 2 路同步 → results/g6-fuse-multi/ms-fused-r4（追加）
#   C 多路逐请求计时（--log-stats）：合并节点 1 路、3 路同步 → results/g6-phase-multi-stats/ms-fused-r4
#   D 中途换指令：合并节点·2 卡、两节点·3 卡 → results/g6-final7-switch
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
export ALLOWED_GPUS="${ALLOWED_GPUS:-0,1,3}" PORT="${PORT:-18590}"
log() { echo "[$(date +%H:%M:%S)] $*"; }
E0=configs/g6final/mstar_final_enc0_pcie.yaml; EF=configs/g6final/mstar_fused_pcie.yaml; E3=configs/g6final/mstar_final_pcie.yaml
STEPS="${STEPS:-A B C D}"
for step in $STEPS; do
  case $step in
    A)
      common=(EXP=g6-final7 STATE=ms-final INSTRS="short long xlong" SESSIONS=3 END=20 MSTAR_A2=1)
      env "${common[@]}" TAG=ms-fused MS_CFG=$EF MSTAR_FUSE_VISION=1 MS_SIDE="M* 合并节点·2 卡" scripts/run_g6_final_cuda.sh
      env "${common[@]}" TAG=ms-enc0 MS_CFG=$E0 MS_SIDE="M* 两节点·2 卡" scripts/run_g6_final_cuda.sh
      env "${common[@]}" TAG=ms-3c MS_CFG=$E3 MS_SIDE="M* 两节点·3 卡" scripts/run_g6_final_cuda.sh
      log "A 完成" ;;
    B)
      EXP=g6-fuse-multi STATE=ms-fused-r4 TAG=ms-fused-r4 ARMS="rt+W" CONFIGS="0 0,0 0,0,0 0,333,667 0,0,0,0 0,0,0,0,0,0" scripts/run_g6_phase_multi_cuda.sh
      EXP=g6-fuse-multi STATE=ms-fused-r4 TAG=ms-fused-r4 ARMS="vws+W" CONFIGS="0,0" scripts/run_g6_phase_multi_cuda.sh
      log "B 完成" ;;
    C)
      EXP=g6-phase-multi-stats STATE=ms-fused-r4 TAG=ms-fused-r4 LOGSTATS=1 SESSIONS=2 CONFIGS="0 0,0,0" scripts/run_g6_phase_multi_cuda.sh
      log "C 完成" ;;
    D)
      common=(EXP=g6-final7-switch STATE=ms-final INSTRS="short long xlong" SESSIONS=3 END=20 MSTAR_A2=1)
      env "${common[@]}" TAG=sw-ms-fused MS_CFG=$EF MSTAR_FUSE_VISION=1 MS_SIDE="M* 合并节点·2 卡" scripts/run_g6_final_switch_cuda.sh
      env "${common[@]}" TAG=sw-ms-3c MS_CFG=$E3 MS_SIDE="M* 两节点·3 卡" scripts/run_g6_final_switch_cuda.sh
      log "D 完成" ;;
  esac
done
