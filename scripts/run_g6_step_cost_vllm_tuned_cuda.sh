#!/usr/bin/env bash
# G6 v2 附：vLLM-Omni 在 RTX 5880 上有没有 fused-MoE 调优表、加表后单步 prefill 快多少（2026-12-16）。
#   vLLM 0.34.0 的 wheel 里没有 5880 的表（日志 "Using default MoE config"）；表复制自另一仓库（configs/vllm_tuned/README.md）。
#   同一 bench.step_cost，default（无表）对 tuned（VLLM_TUNED_CONFIG_FOLDER），各 REPS 次 × 2 轮。
# 用法：ALLOWED_GPUS=3,4 scripts/run_g6_step_cost_vllm_tuned_cuda.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-step-cost-buckets}"; REPS="${REPS:-10}"; WAIT_HOURS=2; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
for v in default tuned; do
  if [[ $v == tuned ]]; then export VLLM_TUNED_CONFIG_FOLDER="$ROOT/configs/vllm_tuned"; else unset VLLM_TUNED_CONFIG_FOLDER; fi
  d="$BASE/vllm-omni-$v"; mkdir -p "$d"
  start_with_retry g6sc-vo-$v 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6sc-vo-$v \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
    --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18543 --shim count || exit 1
  for round in 1 2; do
    "$PY" -m bench.step_cost --base http://localhost:18543 --tag "vllm-omni-$v" --reps "$REPS" --out "$BASE/vllm-omni-$v.jsonl"
  done
  stop_started g6sc-vo-$v
done
