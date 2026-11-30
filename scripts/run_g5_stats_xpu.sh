#!/usr/bin/env bash
# G5 的补充：同一场景（G4 先上传后提问，M1 开），M* 开 --log-stats，记下每个请求从接收到完成的时间线
# （接收 → 预处理完 → conductor 接收 → 首个输出块 → …）与每个 walk 的 CPU 时间，写入 <server>/request_stats.log。
# 只用于拆分 TTFT 中 GPU 节点以外的时间；--log-stats 有少量主机开销，TTFT 不与干净段比较。
# graph32：干净计时（同 run_g5_walk_xpu.sh 的臂与会话数），prefill 桶为 32 与 128 token（短问题不再补到 128）。
# 用法：scripts/run_g5_stats_xpu.sh   （环境变量：EXP PHASES SESSIONS WAIT_HOURS GPU_BUSY_MIB ALLOWED_GPUS）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_xpu.sh
EXP="${EXP:-g5-walk}"
PHASES="${PHASES:-graph-stats eager-stats graph32}"
SESSIONS="${SESSIONS:-4}"
WAIT_HOURS="${WAIT_HOURS:-12}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"

run_variant() {  # run_variant NAME
  local v="$1" d="$BASE/mstar/$1" cfg=configs/bagel_mstar_xpu_i2t.yaml
  (
    unset MSTAR_BAGEL_GRAPH_BATCH_SIZES MSTAR_BAGEL_GRAPH_PREFILL_TOKENS MSTAR_PHASE_TIMING MSTAR_FWD_LOG
    if [[ "$v" == graph* ]]; then
      cfg=configs/bagel_mstar_xpu_i2t_graph.yaml
      export MSTAR_BAGEL_GRAPH_BATCH_SIZES=1 MSTAR_BAGEL_GRAPH_PREFILL_TOKENS=128
    fi
    local stats=(--log-stats) arms=(Q W) n="$SESSIONS"
    if [[ "$v" == graph32 ]]; then
      export MSTAR_BAGEL_GRAPH_PREFILL_TOKENS=32,128; stats=(); arms=(Q W W Q); n=4
    fi
    start_with_retry "g5-$v" 1 "$d" -- scripts/serve_mstar_xpu.sh --name "g5-$v" --model bagel \
      --config "$cfg" --port 18702 --encoder-cache-mb 1024 "${stats[@]}" || exit 1
    local res arm
    for res in 512 980; do
      for arm in "${arms[@]}"; do
        "$PY" -m bench.upload --server-dir "$d/server" --arm $arm --sessions "$n" --questions 3 \
          --res $res --warmup-text "Look at this image." --session-tag "$arm-$res-$RANDOM" \
          --out "$d/records.jsonl" || { stop_started "g5-$v"; exit 1; }
      done
    done
    stop_started "g5-$v"
  )
}

rc=0
for p in $PHASES; do run_variant "$p" || { log "$p 段失败"; rc=1; }; done
exit $rc
