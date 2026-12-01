#!/usr/bin/env bash
# G5：Qwen3-Omni 常驻指令 + 视频流（bench/monitor.py）。第一次请求带指令，之后只有帧到来，每秒按同一条指令请求一次，
# 14 s 时换指令。比较指令放在帧之前（head）与之后（tail）；vLLM-Omni 另测自带的 WS 视频流端点（同一条指令反复提问）。
#
# 用法：scripts/run_g5_monitor_cuda.sh   （环境变量：EXP PHASES SESSIONS WAIT_HOURS）
#   W=1：两边都加“帧到达即预热”（W 臂），记录写 records-w.jsonl。
#   PHASES 默认 "vo mstar"：vo = vLLM-Omni（聊天接口 head/tail + WS）；mstar = M* 全部改动（M1..C4，C4 当前默认规则）。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g5-monitor}"
PHASES="${PHASES:-vo mstar}"
SESSIONS="${SESSIONS:-3}"
WAIT_HOURS="${WAIT_HOURS:-12}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
MON="--period 1 --start 2 --change 14 --end 24 --max-tokens 8"
W="${W:-0}"                               # W=1：帧到达即预热（--warm），记录写 records-w.jsonl，不再测 WS
REC=records.jsonl; [[ "$W" == 1 ]] && { MON="$MON --warm"; REC=records-w.jsonl; }
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

run_pos() {  # run_pos SERVER_DIR OUT [EXTRA...]：head 与 tail 交错，每种 SESSIONS 个会话
  local sd="$1" out="$2"; shift 2
  local s pos
  for ((s = 0; s < SESSIONS; s++)); do
    for pos in head tail; do
      "$PY" -m bench.monitor --server-dir "$sd" --text-pos $pos $MON --sessions 1 --session-tag "$pos-$s" \
        --out "$out" "$@" || return 1
    done
  done
}

run_vo() {
  local d="$BASE/vllm-omni"
  start_with_retry g5-vo 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g5-vo \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
    --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18501 --shim count || return 1
  run_pos "$d/server" "$d/$REC" || return 1
  [[ "$W" == 1 ]] && { stop_started g5-vo; return 0; }
  # 自带的 WS 端点：每秒一次 video.query（同一条指令），提问期间客户端不送帧（vo_ws 的做法）
  "$PY" -m bench.vo_ws --server-dir "$d/server" --monitor --change 14 --max-tokens 8 \
    --queries "$(seq -s, 2 24)" --sessions "$SESSIONS" --session-tag ws --out "$d/ws.jsonl" || return 1
  stop_started g5-vo
}

run_mstar() {  # M1 + M3(16) + M3b + M4 + C1 + C2 + C4（引用、c4_warm 按最近一个请求、不留像素）
  local d="$BASE/mstar"
  export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 \
    MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_C1=1 MSTAR_C2=1 MSTAR_C4=1
  start_with_retry g5-mstar 3 "$d" -- scripts/serve_mstar_cuda.sh --name g5-mstar --model qwen3_omni \
    --config configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_c2.yaml --port 18502 --encoder-cache-mb 2048 || return 1
  run_pos "$d/server" "$d/$REC" --c4 || return 1
  stop_started g5-mstar
}

rc=0
for p in $PHASES; do
  case "$p" in
    vo) run_vo || { log "vLLM-Omni 段失败"; rc=1; } ;;
    mstar) run_mstar || { log "M* 段失败"; rc=1; } ;;
    *) log "未知段 $p"; rc=1 ;;
  esac
done

exit $rc
