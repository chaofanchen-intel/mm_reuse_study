#!/usr/bin/env bash
# G5b：常驻指令 + 视频流，指令长度 × 位置 × 是否预热（bench/monitor.py --instr）。14 s 时换成措辞与任务都不同的
# 第二条指令（bench/monitor_texts.py）。vLLM-Omni 另测自带的 WS 视频流端点；M* 测三种变体：
#   C4        全部改动（M1..C4），预热帧一组（C1 整组跳过）+ 新帧一组：每个请求 2 个图像 walk
#   C6        C4 + MSTAR_C6：新帧并入预热组，每个请求 1 个图像 walk（客户端仍发 c4_warm 提示与帧引用）
#   onegroup  不靠客户端提示：MSTAR_GROUP_IMAGES=64 让全部帧一组，C1 在组内跳过已覆盖的帧；客户端每次重发全部 JPEG
#
# 用法：scripts/run_g5_long_cuda.sh   （环境变量：EXP PHASES INSTRS SESSIONS WAIT_HOURS ALLOWED_GPUS）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g5-long}"
PHASES="${PHASES:-vo c4 c6 onegroup}"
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
  local instr w s pos
  for instr in $INSTRS; do
    for w in "" "--warm"; do
      for ((s = 0; s < SESSIONS; s++)); do
        for pos in head tail; do
          "$PY" -m bench.monitor --server-dir "$sd" --text-pos $pos --instr "$instr" $MON $w --sessions 1 \
            --session-tag "$instr-$pos${w:+-w}-$s" --variant "$var" --out "$out" "$@" || return 1
        done
      done
    done
  done
}

run_vo() {
  local d="$BASE/vllm-omni" instr
  start_with_retry g5l-vo 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g5l-vo \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
    --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18501 --shim count || return 1
  run_matrix "$d/server" "$d/records.jsonl" vllm-omni || return 1
  for instr in $INSTRS; do   # 自带 WS 端点：指令固定在帧之后，端点自己预热
    "$PY" -m bench.vo_ws --server-dir "$d/server" --monitor --instr "$instr" --change 14 --max-tokens 8 \
      --queries "$(seq -s, 2 24)" --sessions "$SESSIONS" --session-tag "ws-$instr" --out "$d/ws.jsonl" || return 1
  done
  stop_started g5l-vo
}

run_mstar() {  # run_mstar VARIANT GROUP_IMAGES C6 CLIENT_EXTRA...
  local var="$1" groups="$2" c6="$3"; shift 3
  local d="$BASE/mstar-$var"
  export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES="$groups" \
    MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_C1=1 MSTAR_C2=1 MSTAR_C4=1 MSTAR_C6="$c6"
  start_with_retry "g5l-$var" 3 "$d" -- scripts/serve_mstar_cuda.sh --name "g5l-$var" --model qwen3_omni \
    --config configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_c2.yaml --port 18502 --encoder-cache-mb 2048 || return 1
  run_matrix "$d/server" "$d/records.jsonl" "M* $var" "$@" || return 1
  stop_started "g5l-$var"
}

rc=0
for p in $PHASES; do
  case "$p" in
    vo) run_vo || { log "vLLM-Omni 段失败"; rc=1; } ;;
    c4) run_mstar C4 16 0 --c4 || { log "M* C4 段失败"; rc=1; } ;;
    c6) run_mstar C6 16 1 --c4 || { log "M* C6 段失败"; rc=1; } ;;
    onegroup) run_mstar onegroup 64 0 || { log "M* onegroup 段失败"; rc=1; } ;;
    *) log "未知段 $p"; rc=1 ;;
  esac
done

exit $rc
