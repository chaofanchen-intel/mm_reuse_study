#!/usr/bin/env bash
# G6（M* 补丁）：C7 会话接口 /v1/video/stream —— 指令只发一次，之后客户端只推帧，服务端每 2 帧自动回答一次（bench/instr_once.py --mode msess）。
#   native  研究改动全关（只开 M0：5880 上 Talker 不建图，否则启动失败），上游配置的副本 + C7 路由
#   all     再开 M1 / M3(16) / M3b / M4 / C1 / C2（大步配置 + 编码器单独一卡）：预热后被覆盖的帧不再编码、不传
# 每种都测 预热（--prewarm）与不预热。
#
# 用法：scripts/run_g6_mstar_session_cuda.sh   （环境变量：EXP PHASES INSTRS SESSIONS END WAIT_HOURS WARMS）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-instr-once}"
PHASES="${PHASES:-native all}"
INSTRS="${INSTRS:-short long xlong}"
SESSIONS="${SESSIONS:-3}"
END="${END:-20}"
WAIT_HOURS="${WAIT_HOURS:-12}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run-session.pid"

run_phase() {  # run_phase NAME CONFIG [serve 额外参数...]
  local ph="$1" config="$2"; shift 2
  local d="$BASE/mstar-c7-$ph" instr s w
  start_with_retry "g6s-$ph" 3 "$d" -- scripts/serve_mstar_cuda.sh --name "g6s-$ph" --model qwen3_omni \
    --config "$config" --port 18502 "$@" || return 1
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for w in ${WARMS-"" "--prewarm"}; do
        "$PY" -m bench.instr_once --server-dir "$d/server" --mode msess $w --instr "$instr" --end "$END" --sessions 1 \
          --session-tag "msess$w-$s" --variant "M* C7 $ph" --out "$d/records.jsonl" || return 1
      done
    done
  done
  stop_started "g6s-$ph"
}

export MSTAR_SPEECH_NODES_EAGER=1
rc=0
for p in $PHASES; do
  case "$p" in
    native)
      unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_GROUP_IMAGES MSTAR_MEDIA_KEYS MSTAR_PREPROCESS_CACHE_MB MSTAR_MAX_MEDIA_FILES
      run_phase native configs/qwen3omni_mstar_thinker_tp2.yaml || { log "native 段失败"; rc=1; } ;;
    all)
      export MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096 \
        MSTAR_C1=1 MSTAR_C2=1
      run_phase all configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_c2.yaml --encoder-cache-mb 2048 \
        || { log "all 段失败"; rc=1; } ;;
    *) log "未知段 $p"; rc=1 ;;
  esac
done
exit $rc
