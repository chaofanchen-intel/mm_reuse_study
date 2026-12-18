#!/usr/bin/env bash
# G6 第四轮（2026-12-18）：M* 交接与 allreduce 的 A/B，同一组卡、依次跑（不与别的 M* 服务同时跑，避免 CPU 争用）。
#   ab0   最终版（configs/g6final/mstar_final.yaml），重新测一遍作同批基线
#   a1    + A1：Thinker TP allreduce 用 FlashInfer PCIe IPC（configs/g6final/mstar_final_pcie.yaml）
#   a1a2  + A2：分组图像行的位置在主机上一次算好（MSTAR_A2=1）
#   之后 nsys：a1a2，很长 / 短指令各一次（与 results/g6-nsys-final、g6-nsys-short 的最终版对照）
# 用法：ALLOWED_GPUS=0,1,6 scripts/run_g6_handoff_ab_cuda.sh   （STEPS 可选：默认 "ab0 a1 a1a2 nsys"）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
STEPS="${STEPS:-ab0 a1 a1a2 nsys}"; export EXP="${EXP:-g6-handoff}" PORT="${PORT:-18573}"
for s in $STEPS; do
  case $s in
    ab0)  STATE=ms-final TAG=ms-final-ab0 MS_SIDE="M* 最终" scripts/run_g6_final_cuda.sh ;;
    a1)   STATE=ms-final TAG=ms-final-a1 MS_CFG=configs/g6final/mstar_final_pcie.yaml \
            MS_SIDE="M* 最终+PCIe allreduce" scripts/run_g6_final_cuda.sh ;;
    a1a2) MSTAR_A2=1 STATE=ms-final TAG=ms-final-a1a2 MS_CFG=configs/g6final/mstar_final_pcie.yaml \
            MS_SIDE="M* 最终+PCIe allreduce+主机算位置" scripts/run_g6_final_cuda.sh ;;
    nsys)
      for instr in xlong short; do
        EXP=g6-nsys-handoff-$instr INSTR=$instr PHASES=ms-a1a2 MS_CFG=configs/g6final/mstar_final_pcie.yaml \
          MS_ENV="MSTAR_F2=1 MSTAR_TOKEN_CACHE=1 MSTAR_KERNEL_TABLES=$ROOT/configs/kernel_tables MSTAR_A2=1" \
          scripts/run_g6_nsys_cuda.sh
      done ;;
  esac
done
