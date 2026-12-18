#!/usr/bin/env bash
# G6 第三轮（2026-12-17）：多路摄像头。NCAM 路会话同时连同一服务（同一指令、各自的帧），每路与单路完全相同
# （bench/instr_once，每路一个进程）。看 M* 的放置（编码器单独一张卡）在多路时的作用。
#   STATE：ms-final（编码器放第 3 卡）ms-final-enc0（同上但编码器与 Thinker rank 0 同卡）vo-final
#          第四轮：ms-final-r4、ms-final-enc0-r4（分别对应上面两个，加 PCIe allreduce + 主机算位置）
#   做法：视频流 + 预热、realtime + 预热、聊天接口；xlong 指令
# 用法：STATE=ms-final NCAM=3 ALLOWED_GPUS=0,1,6 PORT=18590 scripts/run_g6_final_multi_cuda.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-final-multi}"; INSTRS="${INSTRS:-xlong}"; SESSIONS="${SESSIONS:-3}"; END="${END:-20}"; NCAM="${NCAM:-3}"
STATE="${STATE:?}"; PORT="${PORT:-18590}"; ARMS="${ARMS:-vws+W rt+W chat}"
WAIT_HOURS=4; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
d="$BASE/$STATE-n$NCAM"; mkdir -p "$d"
UNI="--vws-knobs --consume --history 0"
multi() {   # multi <variant> <mode> <instr> <s> [args...]
  local v="$1" m="$2" instr="$3" s="$4"; shift 4
  local pids=() k
  for ((k = 0; k < NCAM; k++)); do
    "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$m" --instr "$instr" --end "$END" --sessions 1 \
      --session-tag "$m-$s-cam$k" --variant "$v" --out "$d/records-c$k.jsonl" "$@" > "$d/client-c$k.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  log "$v $m $instr $s 完成"
}
case $STATE in
  ms-*)
    W="$ROOT/external/mstar-v2"
    export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$W/rust/server/target/release/mstar-server"
    unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_ENCODER_CACHE_SYNC
    export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_F1=1 MSTAR_F2=1 MSTAR_TOKEN_CACHE=1 MSTAR_KERNEL_TABLES="$ROOT/configs/kernel_tables" \
      MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_MEDIA_KEYS=1 MSTAR_MAX_MEDIA_FILES=64
    cfg=configs/g6final/mstar_final.yaml; side="M* 最终"
    [[ $STATE == ms-final-enc0 ]] && { cfg=configs/g6final/mstar_final_enc0.yaml; side="M* 最终(编码器同卡)"; }
    # 第四轮代码（PCIe allreduce + 主机算位置）：ms-final-r4 = 3 卡（编码器独占第 3 卡），ms-final-enc0-r4 = 2 卡计算（编码器与 Thinker 同卡）
    [[ $STATE == ms-final-r4 ]] && { cfg=configs/g6final/mstar_final_pcie.yaml; export MSTAR_A2=1; side="M* 最终+PCIe allreduce+主机算位置"; }
    [[ $STATE == ms-final-enc0-r4 ]] && { cfg=configs/g6final/mstar_final_enc0_pcie.yaml; export MSTAR_A2=1; side="M* 卡数对等版（编码器同卡+PCIe allreduce+主机算位置）"; }
    start_with_retry g6fm-$STATE 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6fm-$STATE --model qwen3_omni \
      --config $cfg --port $PORT --encoder-cache-mb 2048 --timeout 3600 || exit 1 ;;
  vo-final)
    export VLLM_TUNED_CONFIG_FOLDER="$ROOT/configs/vllm_tuned"; side="vLLM-Omni 最终"
    start_with_retry g6fm-$STATE 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6fm-$STATE \
      --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
      --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port $PORT --shim off || exit 1 ;;
esac
"$PY" -m bench.instr_once --server-dir "$d/server" --mode chat-sys --instr short --end 4 --sessions 1 \
  --session-tag warmup --variant "$side 热身" --out "$d/records-warmup.jsonl" | tail -1
for instr in $INSTRS; do
  for ((s = 0; s < SESSIONS; s++)); do
    for arm in $ARMS; do
      case "$STATE:$arm" in
        vo-final:rt+W) multi "$side" rt "$instr" "$s" --single-render --prewarm ;;
        *:vws+W) multi "$side" vws "$instr" "$s" $UNI --prewarm ;;
        *:rt+W)  multi "$side" rt "$instr" "$s" --prewarm ;;
        *:chat)  multi "$side" chat-sys "$instr" "$s" ;;
      esac
    done
  done
done
stop_started g6fm-$STATE
log "完成 $STATE n$NCAM"
