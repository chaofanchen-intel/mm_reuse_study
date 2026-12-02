#!/usr/bin/env bash
# G5c：常驻指令 + 视频流，帧缓冲有上限（接 G5b 的只增）。LOADS：window = 滑动窗口（只留最近 WINDOW 帧，每来一帧丢最老的
# 一帧）；segment = 攒满 WINDOW 帧清空重来。其余同 G5b：指令长度 × 位置 × 是否预热，14 s 换任务。
# vLLM-Omni（聊天接口）与 M* C6（全部改动 + MSTAR_C6）。
#
# 用法：scripts/run_g5_window_cuda.sh   （环境变量：EXP PHASES LOADS WINDOW INSTRS SESSIONS WAIT_HOURS ALLOWED_GPUS）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g5-window}"
PHASES="${PHASES:-vo c6}"
LOADS="${LOADS:-window segment}"
WINDOW="${WINDOW:-16}"
INSTRS="${INSTRS:-short long xlong}"
SESSIONS="${SESSIONS:-3}"
WAIT_HOURS="${WAIT_HOURS:-12}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
MON="--period 1 --start 2 --change 14 --end 24 --max-tokens 8"
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

run_matrix() {  # run_matrix SERVER_DIR OUT VARIANT [EXTRA...]：长度 × (不预热, 预热) × 会话 × (head, tail) 交错
  local sd="$1" out="$2" var="$3"; shift 3
  local load instr w s pos
  for load in $LOADS; do
  for instr in $INSTRS; do
    for w in "" "--warm"; do
      for ((s = 0; s < SESSIONS; s++)); do
        for pos in head tail; do
          "$PY" -m bench.monitor --server-dir "$sd" --text-pos $pos --instr "$instr" $MON $w --sessions 1 \
            --load "$load" --window "$WINDOW" --session-tag "$load-$instr-$pos${w:+-w}-$s" --variant "$var" \
            --out "$out" "$@" || return 1
        done
      done
    done
  done
  done
}

run_vo() {
  local d="$BASE/vllm-omni" instr
  start_with_retry g5w-vo 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g5w-vo \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
    --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18501 --shim count || return 1
  run_matrix "$d/server" "$d/records.jsonl" vllm-omni || return 1
  stop_started g5w-vo
}

run_mstar() {  # run_mstar VARIANT GROUP_IMAGES C6 CLIENT_EXTRA...
  local var="$1" groups="$2" c6="$3"; shift 3
  local d="$BASE/mstar-$var"
  export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES="$groups" \
    MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_C1=1 MSTAR_C2=1 MSTAR_C4=1 MSTAR_C6="$c6"
  start_with_retry "g5w-$var" 3 "$d" -- scripts/serve_mstar_cuda.sh --name "g5w-$var" --model qwen3_omni \
    --config configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_c2.yaml --port 18502 --encoder-cache-mb 2048 || return 1
  run_matrix "$d/server" "$d/records.jsonl" "M* $var" "$@" || return 1
  stop_started "g5w-$var"
}

rc=0
for p in $PHASES; do
  case "$p" in
    vo) run_vo || { log "vLLM-Omni 段失败"; rc=1; } ;;
    c6) run_mstar C6 16 1 --c4 || { log "M* C6 段失败"; rc=1; } ;;
    *) log "未知段 $p"; rc=1 ;;
  esac
done

exit $rc
