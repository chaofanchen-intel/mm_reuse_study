#!/usr/bin/env bash
# G5（B70）：BAGEL 每个 walk 的固定开销——XPU 图能省多少，剩下的花在哪里。
# 场景与 G4 相同（先上传图像、稍后提问；bench/upload.py，Q/W 两臂，512 与 980），M* 都开 M1（ViT 输出缓存 1024 MB）。
#   graph       开 XPU 图（configs/bagel_mstar_xpu_i2t_graph.yaml，只捕获 batch 1、128 token prefill 桶），干净计时
#   eager       原配置（eager），干净计时，作为同日基线
#   graph-diag  同 graph，另开 MSTAR_PHASE_TIMING（worker 分阶段计时，写入 server.log）与 MSTAR_FWD_LOG（LLM 每步同步计时）
#   eager-diag  同 eager，另开上面两项诊断
# 诊断段的 TTFT 含同步开销，只用来拆分，不与干净段比较。
# 用法：scripts/run_g5_walk_xpu.sh   （环境变量：EXP PHASES SESSIONS QUESTIONS WAIT_HOURS GPU_BUSY_MIB ALLOWED_GPUS PHASE_PERIOD）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_xpu.sh
EXP="${EXP:-g5-walk}"
PHASES="${PHASES:-graph eager graph-diag eager-diag}"
SESSIONS="${SESSIONS:-8}"
QUESTIONS="${QUESTIONS:-3}"
WAIT_HOURS="${WAIT_HOURS:-12}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PHASE_PERIOD="${PHASE_PERIOD:-20}"
WARMUP_TEXT="${WARMUP_TEXT:-Look at this image.}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

run_arms() {  # run_arms SERVER_DIR OUT（与 run_g4_bagel_upload_xpu.sh 相同）
  local res arm
  for res in 512 980; do
    for arm in Q W W Q; do
      "$PY" -m bench.upload --server-dir "$1" --arm $arm --sessions $(( SESSIONS / 2 )) --questions "$QUESTIONS" \
        --res $res --warmup-text "$WARMUP_TEXT" --session-tag "$arm-$res-$RANDOM" --out "$2" || return 1
    done
  done
}

run_variant() {  # run_variant NAME
  local v="$1" d="$BASE/mstar/$1" cfg=configs/bagel_mstar_xpu_i2t.yaml
  (
    unset MSTAR_BAGEL_GRAPH_BATCH_SIZES MSTAR_BAGEL_GRAPH_PREFILL_TOKENS MSTAR_PHASE_TIMING MSTAR_FWD_LOG
    if [[ "$v" == graph* ]]; then
      cfg=configs/bagel_mstar_xpu_i2t_graph.yaml
      export MSTAR_BAGEL_GRAPH_BATCH_SIZES=1 MSTAR_BAGEL_GRAPH_PREFILL_TOKENS=128
    fi
    if [[ "$v" == *-diag ]]; then
      mkdir -p "$d/server"; rm -f "$d/server/fwd.log"
      export MSTAR_PHASE_TIMING="$PHASE_PERIOD" MSTAR_FWD_LOG="$(cd "$d/server" && pwd)/fwd.log"
    fi
    start_with_retry "g5-$v" 1 "$d" -- scripts/serve_mstar_xpu.sh --name "g5-$v" --model bagel \
      --config "$cfg" --port 18701 --encoder-cache-mb 1024 || exit 1
    run_arms "$d/server" "$d/records.jsonl" || { stop_started "g5-$v"; exit 1; }
    stop_started "g5-$v"
  )
}

rc=0
for p in $PHASES; do
  case "$p" in
    graph|eager|graph-diag|eager-diag) run_variant "$p" || { log "$p 段失败"; rc=1; } ;;
    *) log "未知段 $p"; rc=1 ;;
  esac
done
shopt -s nullglob
recs=("$BASE"/mstar/{graph,eager}/records.jsonl)
(( ${#recs[@]} )) && "$PY" -m bench.upload_summary "${recs[@]}" > "$BASE/summary.md" && log "汇总：$BASE/summary.md"
exit $rc
