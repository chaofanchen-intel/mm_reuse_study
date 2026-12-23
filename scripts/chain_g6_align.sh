#!/usr/bin/env bash
# 2026-12-23：验证“M* 预热后短/长指令比很长指令慢，是 128 token 分页余数 + CUDA 图档位补齐造成的”。
# 合并节点·2 卡、只跑视频流 + 预热，三种指令；三组只差 prefill_vision 档位：基线 / 加 416、448 / 去掉 320、384。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
export ALLOWED_GPUS="${ALLOWED_GPUS:-0,1,3}" PORT="${PORT:-18590}"
C=configs/g6final
for pair in base:$C/mstar_fused_pcie.yaml b416:$C/mstar_fused_pcie_b416.yaml no320:$C/mstar_fused_pcie_no320.yaml; do
  tag=${pair%%:*}; cfg=${pair#*:}
  env EXP=g6-align STATE=ms-final INSTRS="short long xlong" SESSIONS=3 END=20 ARMS="vws+W" MSTAR_A2=1 MSTAR_FUSE_VISION=1 \
    TAG=$tag MS_CFG=$cfg MS_SIDE="M* 合并节点·2 卡 $tag" scripts/run_g6_final_cuda.sh
done
echo "[$(date +%H:%M:%S)] chain_g6_align 完成"
