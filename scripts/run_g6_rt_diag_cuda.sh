#!/usr/bin/env bash
# G6 附：vLLM-Omni /v1/realtime 比聊天接口多出的约 50 ms 在哪。
# 服务端临时加了计时日志（[rt-trace]）与开关文件 /tmp/rt_skip_probe（存在时跳过 response.create 的 token 预算探测）；
# 同一个服务里交替跑 rt（探测开/关）与 chat-sys，各 SESSIONS 个会话。诊断改动不进补丁，只存 diff（results/g6-diag/rt-trace.diff）。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-diag}"; INSTR="${INSTR:-long}"; SESSIONS="${SESSIONS:-3}"; END="${END:-20}"
WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"; d="$BASE/vllm-omni-2"
source scripts/_queue_common.sh
rm -f /tmp/rt_skip_probe
start_with_retry g6-vo2 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6-vo2 \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
  --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18501 --shim count || exit 1
for ((s = 0; s < SESSIONS; s++)); do
  for st in probe skip chat; do
    mode=rt; tag="rt-$st-$s"
    case "$st" in skip) touch /tmp/rt_skip_probe ;; *) rm -f /tmp/rt_skip_probe ;; esac
    [[ $st == chat ]] && mode=chat-sys
    "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$mode" --instr "$INSTR" --end "$END" --sessions 1 \
      --session-tag "$tag" --variant "vo $st" --out "$d/records.jsonl" | tail -1
  done
done
rm -f /tmp/rt_skip_probe
stop_started g6-vo2
