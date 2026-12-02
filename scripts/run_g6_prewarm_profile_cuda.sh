#!/usr/bin/env bash
# G6 附：M* C7 预热时比 vLLM-Omni 慢的 26–37 ms 花在哪。
# M*（研究改动全开）+ C7，开 --log-stats（request_stats.log：每个请求的时间线与各 walk 耗时）、MSTAR_PREPROCESS_LOG、MSTAR_FWD_LOG，
# 跑 预热 / 不预热 会话；请求时间线按 chat 请求 id（vidturn-* / vidwarm-*）区分回答与预热。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
VARIANT="${VARIANT:-all}"   # all：M1/M3/M3b/M4/C1/C2；noc1：去掉 C1 与 C2（开头文本不单独成步），大步配置
EXP="${EXP:-g6-prewarm-profile}"; INSTR="${INSTR:-long}"; SESSIONS="${SESSIONS:-2}"; END="${END:-20}"
WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"; d="$BASE/mstar-c7-$VARIANT"
source scripts/_queue_common.sh
export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 \
  MSTAR_PREPROCESS_CACHE_MB=4096
CONFIG=configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_c2.yaml
case "$VARIANT" in
  all) export MSTAR_C1=1 MSTAR_C2=1 ;;
  noc1) unset MSTAR_C1 MSTAR_C2; CONFIG=configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml ;;
  *) echo "未知变体 $VARIANT" >&2; exit 2 ;;
esac
mkdir -p "$d/server"
export MSTAR_PREPROCESS_LOG="$ROOT/$d/server/preprocess.log" MSTAR_FWD_LOG="$ROOT/$d/server/fwd.log"
start_with_retry g6-pp 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6-pp --model qwen3_omni \
  --config "$CONFIG" --port 18502 --encoder-cache-mb 2048 --log-stats || exit 1
for ((s = 0; s < SESSIONS; s++)); do
  for w in "--prewarm" ""; do
    "$PY" -m bench.instr_once --server-dir "$d/server" --mode msess $w --instr "$INSTR" --end "$END" --sessions 1 \
      --session-tag "msess$w-$s" --variant "M* C7 all profile" --out "$d/records.jsonl" | tail -1
  done
done
stop_started g6-pp
