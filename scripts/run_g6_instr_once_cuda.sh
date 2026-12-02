#!/usr/bin/env bash
# G6：指令只给一次，之后只来视频流，每次只算新到的帧（bench/instr_once.py）。
#   vLLM-Omni：chat-sys / chat-tail（聊天接口）、rt（/v1/realtime）、vws（/v1/video/chat/stream）
#   M*：chat-sys / chat-tail，复用相关的研究改动全部关闭（只开 M0：5880 上 Talker 不建图，否则启动失败），上游配置 qwen3omni_thinker_tp2 的副本
#
# 用法：scripts/run_g6_instr_once_cuda.sh   （环境变量：EXP PHASES MODES_VO MODES_MS INSTRS SESSIONS END WAIT_HOURS）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-instr-once}"
PHASES="${PHASES:-vo mstar}"
MODES_VO="${MODES_VO:-chat-sys chat-tail rt vws}"
MODES_MS="${MODES_MS:-chat-sys chat-tail}"
INSTRS="${INSTRS:-short long xlong}"
SESSIONS="${SESSIONS:-3}"
END="${END:-20}"
WAIT_HOURS="${WAIT_HOURS:-12}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

run_matrix() {  # run_matrix SERVER_DIR OUT VARIANT MODES：长度 × 会话 × 模式 交错
  local sd="$1" out="$2" var="$3" modes="$4" instr s m
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for m in $modes; do
        "$PY" -m bench.instr_once --server-dir "$sd" --mode "$m" --instr "$instr" --end "$END" --sessions 1 \
          --session-tag "$m-$s" --variant "$var" --out "$out" || return 1
      done
    done
  done
}

run_vo() {
  local d="$BASE/vllm-omni"
  start_with_retry g6-vo 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6-vo \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
    --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18501 --shim count || return 1
  run_matrix "$d/server" "$d/records.jsonl" vllm-omni "$MODES_VO" || return 1
  stop_started g6-vo
}

run_mstar() {
  local d="$BASE/mstar"
  export MSTAR_SPEECH_NODES_EAGER=1   # M0：5880 上 Talker 的 Triton 核超共享内存上限，启动失败；与复用无关
  unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_GROUP_IMAGES MSTAR_MEDIA_KEYS MSTAR_PREPROCESS_CACHE_MB MSTAR_MAX_MEDIA_FILES
  start_with_retry g6-ms 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6-ms --model qwen3_omni \
    --config configs/qwen3omni_mstar_thinker_tp2.yaml --port 18502 || return 1
  run_matrix "$d/server" "$d/records.jsonl" "M*" "$MODES_MS" || return 1
  stop_started g6-ms
}

run_mstar_all() {  # 研究改动全开（M1/M3/M3b/M4/C1/C2，大步配置）：原生 M* 在 TP2 前缀命中时会崩（NOTES），用它补 M* 的聊天接口对照
  local d="$BASE/mstar-all"
  export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 \
    MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_C1=1 MSTAR_C2=1
  start_with_retry g6-msa 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6-msa --model qwen3_omni \
    --config configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_c2.yaml --port 18502 --encoder-cache-mb 2048 || return 1
  run_matrix "$d/server" "$d/records.jsonl" "M* all" "$MODES_MS" || return 1
  stop_started g6-msa
}

rc=0
for p in $PHASES; do
  case "$p" in
    vo) run_vo || { log "vLLM-Omni 段失败"; rc=1; } ;;
    mstar) run_mstar || { log "M* 段失败"; rc=1; } ;;
    mstar-all) run_mstar_all || { log "M* all 段失败"; rc=1; } ;;
    *) log "未知段 $p"; rc=1 ;;
  esac
done
exit $rc
