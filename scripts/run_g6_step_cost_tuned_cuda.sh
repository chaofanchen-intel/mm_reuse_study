#!/usr/bin/env bash
# G6 附：M* 读本研究调出的 RTX 5880 moe_gemm 表（MSTAR_KERNEL_TABLES=configs/kernel_tables）后，step_cost 的结果（对照 mstar.jsonl，-O1、无表）。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-step-cost}"; REPS="${REPS:-10}"; WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"; d="$BASE/mstar-tuned"
source scripts/_queue_common.sh
mkdir -p "$d/server"
export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_KERNEL_TABLES="$ROOT/configs/kernel_tables"
unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_GROUP_IMAGES MSTAR_MEDIA_KEYS MSTAR_PREPROCESS_CACHE_MB MSTAR_MAX_MEDIA_FILES
export MSTAR_FWD_LOG="$ROOT/$d/server/fwd.log"
start_with_retry g6sc-tuned 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6sc-tuned --model qwen3_omni \
  --config configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml --port 18502 --log-stats --timeout 3600 || exit 1
for round in 1 2; do
  "$PY" -m bench.step_cost --base http://localhost:18502 --tag mstar-tuned --reps "$REPS" --out "$BASE/mstar-tuned.jsonl"
done
stop_started g6sc-tuned
