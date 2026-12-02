#!/usr/bin/env bash
# G6 附：vLLM-Omni /v1/video/chat/stream（预热）一次回答的引擎内时间（/metrics 的队列、预填充、首 token 直方图在会话前后的差），
# 与 M* 的请求时间线（run_g6_prewarm_profile_cuda.sh）对照。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-vo-breakdown}"; INSTR="${INSTR:-long}"; SESSIONS="${SESSIONS:-3}"; END="${END:-20}"
WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"; d="$BASE/vllm-omni"
source scripts/_queue_common.sh
mkdir -p "$d"
start_with_retry g6-vob 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6-vob \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
  --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18501 --shim count || exit 1
for ((s = 0; s < SESSIONS; s++)); do
  for m in vws chat-sys; do
    curl -s localhost:18501/metrics > "$d/metrics-$m-$s-before.txt"
    "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$m" --instr "$INSTR" --end "$END" --sessions 1 \
      --session-tag "$m-$s" --variant "vo $m" --out "$d/records.jsonl" | tail -1
    curl -s localhost:18501/metrics > "$d/metrics-$m-$s-after.txt"
  done
done
stop_started g6-vob
