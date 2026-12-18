#!/usr/bin/env bash
# G6 v2 附：同一接口、同一客户端比 M* 与 vLLM-Omni 的预热 / 不预热（2026-12-16）。
#   两个统一接口，消息完全相同（bench/instr_once 的 vws / rt 做法，只换服务地址）：
#     视频流 /v1/video/chat/stream：会话字段 prewarm / consume_frames / history_messages
#       （vLLM-Omni 补丁 V4；M* 补丁 C8 实现同一协议）。统一口径 = 取走帧、无历史，预热开 / 关。
#     realtime /v1/realtime：会话扩展字段 prewarm（vLLM-Omni V5 / M* C8），single_render（vLLM-Omni V5：截断关闭时只渲染一遍）。
#   vo ：vLLM-Omni（2 卡）：视频流原生 / 统一 ±预热 / 取走+2 条历史（验证历史不破坏前缀）；realtime 原生 / 单遍 ±预热；聊天接口
#   vot：vLLM-Omni + RTX 5880 fused-MoE 调优表（configs/vllm_tuned）：统一视频流 ±预热、realtime 单遍 ±预热、聊天
#   ms ：M* v2（3 卡，编码器与 Thinker rank 0 同卡）：视频流 ±预热、realtime ±预热、C7 ±预热、聊天
#   ms2：M* v2，编码器放第 3 卡（configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2.yaml：只改放置，Thinker prefill 可捕获图）
# 用法：PHASES="ms" ALLOWED_GPUS=0,1,2 scripts/run_g6_v2_unified_cuda.sh；PHASES="vo vot" ALLOWED_GPUS=3,4 ...
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-v2-unified}"; INSTRS="${INSTRS:-short long xlong}"; SESSIONS="${SESSIONS:-3}"; END="${END:-20}"
PHASES="${PHASES:-ms vo}"
WAIT_HOURS=2; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"

UNI="--vws-knobs --consume --history 0"
# run <dir> <variant> <mode> <instr> <s> [args...]
run() {
  local d="$1" v="$2" m="$3" instr="$4" s="$5"; shift 5
  "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$m" --instr "$instr" --end "$END" --sessions 1 \
    --session-tag "$m-$s" --variant "$v" --out "$d/records.jsonl" "$@" | tail -1
}

vo_arms() {   # <dir> <tag> <full|lite>
  local d="$1" t="$2" full="$3"
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      if [[ $full == full ]]; then
        run "$d" "$t 视频流 原生" vws "$instr" "$s"
        [[ $instr == xlong ]] && run "$d" "$t 视频流 取走+2条历史" vws "$instr" "$s" --vws-knobs --consume --history 2 --prewarm
        run "$d" "$t realtime 原生" rt "$instr" "$s"
      fi
      run "$d" "$t 视频流 统一" vws "$instr" "$s" $UNI
      run "$d" "$t 视频流 统一" vws "$instr" "$s" $UNI --prewarm
      run "$d" "$t realtime 单遍" rt "$instr" "$s" --single-render
      run "$d" "$t realtime 单遍" rt "$instr" "$s" --single-render --prewarm
      run "$d" "$t 聊天" chat-sys "$instr" "$s"
    done
  done
}

ms_arms() {   # <dir> <tag>
  local d="$1" t="$2"
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      run "$d" "$t 视频流" vws "$instr" "$s" $UNI
      run "$d" "$t 视频流" vws "$instr" "$s" $UNI --prewarm
      run "$d" "$t realtime" rt "$instr" "$s"
      run "$d" "$t realtime" rt "$instr" "$s" --prewarm
      run "$d" "$t C7" msess "$instr" "$s"
      run "$d" "$t C7" msess "$instr" "$s" --prewarm
      run "$d" "$t 聊天" chat-sys "$instr" "$s"
    done
  done
}

ms_env() {
  W="$ROOT/external/mstar-v2"
  # C8 在 external/mstar-v2 的 Rust 前端里（v1 树的 mstar-server 没有它）
  export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$W/rust/server/target/release/mstar-server"
  unset MSTAR_KERNEL_TABLES MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6
  export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096
}

for ph in $PHASES; do
  case $ph in
    ms|ms2)
      ms_env
      cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml; tag="M*"; name=g6-uni-ms; port=18512
      [[ $ph == ms2 ]] && { cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2.yaml; tag="M*编码器独卡"; name=g6-uni-ms2; port=18514; }
      d="$BASE/mstar-$ph"; mkdir -p "$d"
      start_with_retry $name 3 "$d" -- scripts/serve_mstar_cuda.sh --name $name --model qwen3_omni \
        --config $cfg --port $port --encoder-cache-mb 2048 --log-stats || exit 1
      ms_arms "$d" "$tag"
      stop_started $name ;;
    vo|vot)
      d="$BASE/vllm-omni-$ph"; mkdir -p "$d"; tag="vLLM-Omni"; full=full; name=g6-uni-$ph; port=18511
      if [[ $ph == vot ]]; then export VLLM_TUNED_CONFIG_FOLDER="$ROOT/configs/vllm_tuned"; tag="vLLM-Omni调优表"; full=lite; port=18513
      else unset VLLM_TUNED_CONFIG_FOLDER; fi
      start_with_retry $name 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name $name \
        --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
        --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port $port --shim count || exit 1
      vo_arms "$d" "$tag" $full
      stop_started $name ;;
  esac
done
