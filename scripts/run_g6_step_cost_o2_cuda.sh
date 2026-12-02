#!/usr/bin/env bash
# G6 附：M* 用 -O2（max-autotune，M* 文档要求与别的引擎对比时用的级别）时，step_cost 的结果是否变化。默认 -O1。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-step-cost}"; LEVEL="${LEVEL:-2}"; REPS="${REPS:-10}"; WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE/mstar-o$LEVEL/server"
export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_COMPILE_LEVEL="$LEVEL"
unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_GROUP_IMAGES MSTAR_MEDIA_KEYS MSTAR_PREPROCESS_CACHE_MB MSTAR_MAX_MEDIA_FILES
export MSTAR_FWD_LOG="$ROOT/$BASE/mstar-o$LEVEL/server/fwd.log"
start_with_retry g6sc-o$LEVEL 3 "$BASE/mstar-o$LEVEL" -- scripts/serve_mstar_cuda.sh --name g6sc-o$LEVEL --model qwen3_omni \
  --config configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml --port 18502 --log-stats --timeout 5400 || exit 1
for round in 1 2; do
  "$PY" -m bench.step_cost --base http://localhost:18502 --tag "mstar-o$LEVEL" --reps "$REPS" --out "$BASE/mstar-o$LEVEL.jsonl"
done
stop_started g6sc-o$LEVEL
