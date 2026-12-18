#!/usr/bin/env bash
# G6 v2 附：预热后约 130 ms 的首 token 花在哪（2026-12-16）。
#   ms：M* v2（external/mstar-v2 干净检出 + v2 补丁）开 --log-stats（request_stats.log：每个请求的时间线、各 walk 耗时）；
#       C7 不预热 / 预热，short / xlong，各 SESSIONS 个会话。
#   vo：vLLM-Omni 开 --shim time（scripts/audit_vo：每个请求的前缀命中、编码器调用与耗时、每个引擎步的耗时与 token 数）；
#       chat-sys / vws / rt，short / xlong；每个会话前后取 /metrics。
# 用法：PHASES="ms" ALLOWED_GPUS=0,1,2 scripts/run_g6_v2_breakdown_cuda.sh；PHASES="vo" ALLOWED_GPUS=3,4 ...
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-v2-breakdown}"; INSTRS="${INSTRS:-short xlong}"; SESSIONS="${SESSIONS:-2}"; END="${END:-20}"
PHASES="${PHASES:-ms vo}"
WAIT_HOURS=2; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"

if [[ " $PHASES " == *" ms "* ]]; then
  d="$BASE/mstar-v2"; mkdir -p "$d"
  W="$ROOT/external/mstar-v2"
  export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$ROOT/external/mstar/rust/server/target/release/mstar-server"
  unset MSTAR_KERNEL_TABLES MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6
  export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096
  start_with_retry g6-bd-ms 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6-bd-ms --model qwen3_omni \
    --config configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml --port 18502 --encoder-cache-mb 2048 --log-stats || exit 1
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for w in "" "--prewarm"; do
        "$PY" -m bench.instr_once --server-dir "$d/server" --mode msess $w --instr "$instr" --end "$END" --sessions 1 \
          --session-tag "msess$w-$s" --variant "M* v2 profile" --out "$d/records.jsonl" | tail -1
      done
    done
  done
  stop_started g6-bd-ms
fi

if [[ " $PHASES " == *" vo "* ]]; then
  d="$BASE/vllm-omni"; mkdir -p "$d"
  start_with_retry g6-bd-vo 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6-bd-vo \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
    --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18501 --shim time || exit 1
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for m in chat-sys vws rt; do
        curl -s localhost:18501/metrics > "$d/metrics-$m-$instr-$s-before.txt"
        "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$m" --instr "$instr" --end "$END" --sessions 1 \
          --session-tag "$m-$s" --variant "vo profile" --out "$d/records.jsonl" | tail -1
        curl -s localhost:18501/metrics > "$d/metrics-$m-$instr-$s-after.txt"
      done
    done
  done
  stop_started g6-bd-vo
fi
