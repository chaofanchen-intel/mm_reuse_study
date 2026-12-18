#!/usr/bin/env bash
# G6 v2 附：多路摄像头。N 路会话同时连同一服务（同一指令、各自的帧），每路都是“指令只发一次、之后只推帧”。
# 看图形式的放置（编码器独卡）在多路时是否显出差别（2026-12-16）。客户端与单路相同（bench/instr_once），每路一个进程。
#   msm ：M* v2（编码器与 Thinker rank 0 同卡）      ms2m：M* v2，编码器放第 3 卡（只改放置）
#   vom ：vLLM-Omni（2 卡）
#   做法：视频流统一口径 + 预热（取走帧、无历史）、realtime + 预热（vLLM-Omni 单遍渲染）、聊天接口
# 用法：PHASES="msm ms2m" ALLOWED_GPUS=0,1,2 scripts/run_g6_v2_multi_cuda.sh；PHASES=vom ALLOWED_GPUS=3,4 ...
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-v2-multi}"; INSTRS="${INSTRS:-xlong}"; SESSIONS="${SESSIONS:-3}"; END="${END:-20}"; NCAM="${NCAM:-3}"
PHASES="${PHASES:-msm vom}"
WAIT_HOURS=2; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"
UNI="--vws-knobs --consume --history 0"

# multi <dir> <variant> <mode> <instr> <s> [args...]：NCAM 路同时跑，各写 records-c<k>.jsonl
multi() {
  local d="$1" v="$2" m="$3" instr="$4" s="$5"; shift 5
  local pids=() k
  for ((k = 0; k < NCAM; k++)); do
    "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$m" --instr "$instr" --end "$END" --sessions 1 \
      --session-tag "$m-$s-cam$k" --variant "$v ${NCAM}路" --out "$d/records-c$k.jsonl" "$@" > "$d/client-c$k.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  log "$v $m $instr $s 完成"
}

for ph in $PHASES; do
  case $ph in
    msm|ms2m)
      W="$ROOT/external/mstar-v2"
      export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$W/rust/server/target/release/mstar-server"
      unset MSTAR_KERNEL_TABLES MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6
      export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096
      cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml; tag="M*"; name=g6-mul-ms; port=18522
      [[ $ph == ms2m ]] && { cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2.yaml; tag="M*编码器独卡"; name=g6-mul-ms2; port=18524; }
      d="$BASE/mstar-$ph"; mkdir -p "$d"
      start_with_retry $name 3 "$d" -- scripts/serve_mstar_cuda.sh --name $name --model qwen3_omni \
        --config $cfg --port $port --encoder-cache-mb 2048 || exit 1
      for instr in $INSTRS; do
        for ((s = 0; s < SESSIONS; s++)); do
          multi "$d" "$tag 视频流" vws "$instr" "$s" $UNI --prewarm
          multi "$d" "$tag realtime" rt "$instr" "$s" --prewarm
          multi "$d" "$tag 聊天" chat-sys "$instr" "$s"
        done
      done
      stop_started $name ;;
    vom)
      d="$BASE/vllm-omni-$ph"; mkdir -p "$d"; name=g6-mul-vo
      start_with_retry $name 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name $name \
        --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
        --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18521 --shim count || exit 1
      for instr in $INSTRS; do
        for ((s = 0; s < SESSIONS; s++)); do
          multi "$d" "vLLM-Omni 视频流 统一" vws "$instr" "$s" $UNI --prewarm
          multi "$d" "vLLM-Omni realtime 单遍" rt "$instr" "$s" --single-render --prewarm
          multi "$d" "vLLM-Omni 聊天" chat-sys "$instr" "$s"
        done
      done
      stop_started $name ;;
  esac
done
