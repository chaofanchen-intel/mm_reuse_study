#!/usr/bin/env bash
# G6 附：同样长度的“没见过”的提示（缓存不命中），M*（原生大步配置）与 vLLM-Omni 的首 token 时延随长度的变化（bench/step_cost.py）。
# 用来区分“一次预填充本身”与“图像路径”的开销，与场景无关。两个服务各占自己的卡，客户端串行请求。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-step-cost}"; REPS="${REPS:-10}"; WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE/mstar/server" "$BASE/vllm-omni"
export MSTAR_SPEECH_NODES_EAGER=1
unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_GROUP_IMAGES MSTAR_MEDIA_KEYS MSTAR_PREPROCESS_CACHE_MB MSTAR_MAX_MEDIA_FILES
export MSTAR_FWD_LOG="$ROOT/$BASE/mstar/server/fwd.log"
start_with_retry g6sc-ms 3 "$BASE/mstar" -- scripts/serve_mstar_cuda.sh --name g6sc-ms --model qwen3_omni \
  --config configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml --port 18502 --log-stats || exit 1
start_with_retry g6sc-vo 2 "$BASE/vllm-omni" -- scripts/serve_vllm_omni_cuda.sh --name g6sc-vo \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
  --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18501 --shim count || exit 1
for round in 1 2; do   # 两轮交替，避免先后顺序造成差别
  "$PY" -m bench.step_cost --base http://localhost:18502 --tag mstar --reps "$REPS" --out "$BASE/mstar.jsonl"
  "$PY" -m bench.step_cost --base http://localhost:18501 --tag vllm-omni --reps "$REPS" --out "$BASE/vllm-omni.jsonl"
done
stop_started g6sc-ms; stop_started g6sc-vo
