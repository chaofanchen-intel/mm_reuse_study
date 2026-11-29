#!/usr/bin/env bash
# G1 的 B70（XPU）重复：BAGEL image→text 的 S1–S4，两个框架、各两个前缀臂。与 run_g1_bagel_cuda.sh 相同的序列与参数，
# 只换 XPU 的服务脚本与配置；另加 mstar-m1 段（M* + M1，编码器输出缓存 1024 MB），补 5880 未测的 M1 在 S1–S4 上的结果。
#
# 用法：scripts/run_g1_bagel_xpu.sh   （环境变量：EXP REPEATS RES MAX_TOKENS WAIT_HOURS PHASES GPU_BUSY_MIB ALLOWED_GPUS）
#   PHASES 默认 "mstar mstar-m1 vo-pfx1 vo-pfx0"。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_xpu.sh

EXP="${EXP:-g1}"
REPEATS="${REPEATS:-8}"
RES="${RES:-512,980}"
MAX_TOKENS="${MAX_TOKENS:-32}"
WAIT_HOURS="${WAIT_HOURS:-12}"
PHASES="${PHASES:-mstar mstar-m1 vo-pfx1 vo-pfx0}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"

run_mstar() {  # run_mstar SUBDIR CACHE_MB ENC_TAG
  local d="$BASE/mstar/$1" mb="$2" enc="$3" half=$(( (REPEATS + 1) / 2 )) name="g1-ms-$1"
  start_with_retry "$name" 1 "$d" -- scripts/serve_mstar_xpu.sh --name "$name" --model bagel \
    --config configs/bagel_mstar_xpu_i2t.yaml --port 18301 --encoder-cache-mb "$mb" || return 1
  # 两个臂交错：pfx1 前半、pfx0 前半、pfx1 后半、pfx0 后半（种子不同，图像不同）
  for chunk in 0 1; do
    for arm in pfx1 pfx0; do
      local pc=on wu=1; [[ "$arm" == pfx0 ]] && pc=off
      [[ "$chunk" == 0 && "$arm" == pfx1 ]] && wu=3
      "$PY" -m bench.runner --server-dir "$d/server" --arm "$enc-$arm" --prefix-cache "$pc" \
        --sequences s1,s2,s3,s4 --res "$RES" --repeats "$half" --max-tokens "$MAX_TOKENS" \
        --seed "$chunk" --warmup "$wu" --out "$d/records.jsonl" || return 1
    done
  done
  stop_started "$name"
}

run_vo() {  # run_vo pfx1|pfx0
  local arm="$1" cfg=configs/bagel_vllm_omni_xpu_audit.yaml d="$BASE/vllm-omni/$1"
  [[ "$arm" == pfx0 ]] && cfg=configs/bagel_vllm_omni_xpu_audit_noprefix.yaml
  start_with_retry "g1-vo-$arm" 2 "$d" -- scripts/serve_vllm_omni_xpu.sh --name "g1-vo-$arm" \
    --model ByteDance-Seed/BAGEL-7B-MoT --served-name bagel --deploy-config "$cfg" --port 18401 --shim count \
    || return 1
  "$PY" -m bench.runner --server-dir "$d/server" --arm "enc1-$arm" --prefix-cache on \
    --sequences s1,s2,s3,s4 --res "$RES" --repeats "$REPEATS" --max-tokens "$MAX_TOKENS" \
    --out "$d/records.jsonl" || return 1
  stop_started "g1-vo-$arm"
}

rc=0
for p in $PHASES; do
  case "$p" in
    mstar) run_mstar pfx-arms 0 enc0 || { log "M* 段失败"; rc=1; } ;;
    mstar-m1) run_mstar m1-pfx-arms 1024 m1 || { log "M* M1 段失败"; rc=1; } ;;
    vo-pfx1) run_vo pfx1 || { log "vLLM-Omni pfx1 段失败"; rc=1; } ;;
    vo-pfx0) run_vo pfx0 || { log "vLLM-Omni pfx0 段失败"; rc=1; } ;;
    *) log "未知段 $p"; rc=1 ;;
  esac
done

shopt -s nullglob
recs=("$BASE"/*/*/records.jsonl)
if (( ${#recs[@]} )); then
  python3 -m bench.summarize "${recs[@]}" > "$BASE/summary.md" && log "汇总：$BASE/summary.md"
fi
exit $rc
