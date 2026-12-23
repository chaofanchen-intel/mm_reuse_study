#!/usr/bin/env bash
# G6 第六轮（2026-12-22）：M* 交接的逐段开销与两个结构改动，同一组卡（0,1,2）依次跑，不与别的 M* 服务同时跑。
#   变体（都是第四轮代码 A1+A2）：
#     ms-enc0   2 卡计算，编码器与 Thinker rank 0 同卡（mstar_final_enc0_pcie.yaml），同日基线
#     ms-fused  编码与 Thinker 合成一个节点（F3，MSTAR_FUSE_VISION=1，mstar_fused_pcie.yaml），2 卡计算
#     ms-split  指令单独一个 prefill_text walk（F4，MSTAR_SPLIT_LEAD_TEXT=1），其余同 ms-enc0
#     ms-nogroup 两帧不并组、每帧一对 walk（MSTAR_GROUP_IMAGES=0），其余同 ms-enc0（量一对 walk 的固定开销）
#     ms-3c     3 卡，编码器独占第 3 卡（mstar_final_pcie.yaml），同日对照
#   A 单路首 token（results/g6-fuse）；B nsys 逐段（results/g6-nsys-r6）；C 多路同时到达（results/g6-fuse-multi）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
export ALLOWED_GPUS="${ALLOWED_GPUS:-0,1,2}" PORT="${PORT:-18590}"
log() { echo "[$(date +%H:%M:%S)] $*"; }
E0=configs/g6final/mstar_final_enc0_pcie.yaml; EF=configs/g6final/mstar_fused_pcie.yaml; E3=configs/g6final/mstar_final_pcie.yaml
STEPS="${STEPS:-A B C}"
for step in $STEPS; do
  case $step in
    A)
      common=(EXP=g6-fuse STATE=ms-final INSTRS="short xlong" SESSIONS=3 ARMS="vws+W vws rt+W" END=20 MSTAR_A2=1)
      env "${common[@]}" TAG=ms-enc0 MS_CFG=$E0 MS_SIDE="M* 2 卡（编码器同卡）" scripts/run_g6_final_cuda.sh
      env "${common[@]}" TAG=ms-fused MS_CFG=$EF MSTAR_FUSE_VISION=1 MS_SIDE="M* 合并节点·2 卡" scripts/run_g6_final_cuda.sh
      env "${common[@]}" TAG=ms-split MS_CFG=$E0 MSTAR_SPLIT_LEAD_TEXT=1 MS_SIDE="M* 指令单独 walk·2 卡" scripts/run_g6_final_cuda.sh
      env "${common[@]}" TAG=ms-nogroup MS_CFG=$E0 MS_GROUP=0 MS_SIDE="M* 每帧一对 walk·2 卡" scripts/run_g6_final_cuda.sh
      env "${common[@]}" TAG=ms-3c MS_CFG=$E3 MS_SIDE="M* 3 卡（编码器独占）" scripts/run_g6_final_cuda.sh
      log "A 完成" ;;
    B)
      base="MSTAR_F1=1 MSTAR_F2=1 MSTAR_TOKEN_CACHE=1 MSTAR_KERNEL_TABLES=$ROOT/configs/kernel_tables MSTAR_A2=1"
      for ph in ms-enc0 ms-fused ms-split ms-nogroup ms-3c; do
        case $ph in
          ms-enc0) cfg=$E0; extra="" ;;
          ms-fused) cfg=$EF; extra="MSTAR_FUSE_VISION=1" ;;
          ms-split) cfg=$E0; extra="MSTAR_SPLIT_LEAD_TEXT=1" ;;
          ms-nogroup) cfg=$E0; extra="MSTAR_GROUP_IMAGES=0" ;;
          ms-3c) cfg=$E3; extra="" ;;
        esac
        EXP=g6-nsys-r6 INSTR=xlong END=30 PHASES=$ph MS_CFG=$cfg MS_ENV="$base $extra" scripts/run_g6_nsys_cuda.sh
      done
      log "B 完成" ;;
    C)
      for st in ms-fused-r4 ms-final-enc0-r4; do
        EXP=g6-fuse-multi STATE=$st TAG=$st CONFIGS="0 0,0,0 0,333,667 0,0,0,0 0,0,0,0,0,0" scripts/run_g6_phase_multi_cuda.sh
      done
      log "C 完成" ;;
  esac
done
