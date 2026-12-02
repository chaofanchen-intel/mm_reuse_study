#!/usr/bin/env bash
# G6 附：原生 M* 在 TP2 下“前缀命中时 TP ranks diverged”的触发条件。
# 同一批会话（聊天接口 + C7，long/xlong，各 SESSIONS 个）在不同服务变体上跑，每个会话后检查服务是否还活着；
# 崩了就把日志存成 server-crash-N 并重启，最后统计“崩溃次数 / 会话数”。研究改动全关（只开 M0）。
#   VARIANTS（每个是 名称=配置 [可选环境变量 K=V ...]）见 variant_def
# 用法：scripts/run_g6_crash_probe_cuda.sh   （环境变量：EXP VARIANTS INSTRS MODES SESSIONS END）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-crash}"
VARIANTS="${VARIANTS:-default big}"
INSTRS="${INSTRS:-long xlong}"
MODES="${MODES:-chat-sys msess msess+W}"
SESSIONS="${SESSIONS:-3}"
END="${END:-20}"
WAIT_HOURS="${WAIT_HOURS:-12}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

variant_def() {  # variant_def NAME → 配置路径；额外环境变量由 variant_env 导出
  case "$1" in
    default) echo configs/qwen3omni_mstar_thinker_tp2.yaml ;;       # 每步预算 1024
    big)     echo configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml ;; # 每步预算 16384
    *) return 1 ;;
  esac
}

up() {  # up VARIANT DIR：服务没起或已死就（重）启
  local v="$1" d="$2" n="g6c-$1"
  curl -sf -m 5 http://localhost:18502/v1/models >/dev/null 2>&1 && return 0
  if [[ -d "$d/server" ]]; then
    scripts/stop_serve.sh "$n" >/dev/null 2>&1
    local k=$(ls -d "$d"/server-crash-* 2>/dev/null | wc -l)
    mv "$d/server" "$d/server-crash-$((k + 1))"
  fi
  start_with_retry "$n" 3 "$d" -- scripts/serve_mstar_cuda.sh --name "$n" --model qwen3_omni \
    --config "$(variant_def "$v")" --port 18502
}

export MSTAR_SPEECH_NODES_EAGER=1
unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_GROUP_IMAGES MSTAR_MEDIA_KEYS MSTAR_PREPROCESS_CACHE_MB MSTAR_MAX_MEDIA_FILES
for v in $VARIANTS; do
  d="$BASE/$v"; mkdir -p "$d"; : > "$d/probe.log"
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for m in $MODES; do
        up "$v" "$d" || { log "$v 启动失败"; break 3; }
        mode="${m%+W}"; w=""; [[ "$m" == *+W ]] && w="--prewarm"
        "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$mode" $w --instr "$instr" --end "$END" --sessions 1 \
          --session-tag "$m-$s" --variant "probe $v" --out "$d/records.jsonl" >/dev/null 2>&1
        sleep 2
        if curl -sf -m 5 http://localhost:18502/v1/models >/dev/null 2>&1; then r=ok; else r=CRASH; fi
        echo "$v $m $instr $s $r $(grep -c 'TP ranks diverged' "$d/server/server.log" 2>/dev/null)" | tee -a "$d/probe.log"
      done
    done
  done
  scripts/stop_serve.sh "g6c-$v" >/dev/null 2>&1; STARTED=()
done
