#!/usr/bin/env bash
# v2 BAGEL 一次看 2 帧：vLLM-Omni 上游写死每个提示最多 1 张图（OmniBagelProcessingInfo.get_supported_mm_limits），
# 补丁 V2（patches/v2/vllm-omni-v0.34.0-v2.patch）把它改成 VLLM_OMNI_BAGEL_MAX_IMAGES（默认 1 = 上游）。
#   vo     vLLM-Omni BAGEL + V2（VLLM_OMNI_BAGEL_MAX_IMAGES=2；V2 另修正背靠背的图共用一个位置的问题，见补丁说明）：
#          1) bench.two_image_probe：两张颜色不同的图，问两张各是什么颜色（看模型是否分别看到两张）
#          2) 场景六每次 2 帧（每秒 2 帧、每秒回答一次）：rt / vws / chat-sys
#   mstar  M* BAGEL：同一个 two_image_probe（参照；M* 的场景数据在 results/g6-v2-bagel）
# 用法：scripts/run_g6_v2_bagel2_cuda.sh   （环境变量：EXP PHASES INSTRS SESSIONS END N_PROBE）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-v2-bagel2}"; PHASES="${PHASES:-vo mstar}"; INSTRS="${INSTRS:-short long xlong}"
SESSIONS="${SESSIONS:-3}"; END="${END:-20}"; N_PROBE="${N_PROBE:-24}"; WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

for p in $PHASES; do
  case "$p" in
    vo)
      d="$BASE/vllm-omni"
      grep -q VLLM_OMNI_BAGEL_MAX_IMAGES external/vllm-omni/vllm_omni/model_executor/models/bagel/bagel.py \
        || { log "external/vllm-omni 没有 V2 补丁"; continue; }
      export VLLM_OMNI_BAGEL_MAX_IMAGES=2
      start_with_retry g6b2-vo 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6b2-vo \
        --model ByteDance-Seed/BAGEL-7B-MoT --served-name bagel --deploy-config configs/bagel_vllm_omni_audit.yaml \
        --port 18504 --shim count || { log "vLLM-Omni 启动失败"; continue; }
      "$PY" -m bench.two_image_probe --server-dir "$d/server" --model bagel --n "$N_PROBE" --tag vllm-omni-V2 \
        --out "$d/probe.jsonl" | tail -3
      for instr in $INSTRS; do
        for ((s = 0; s < SESSIONS; s++)); do
          for m in rt vws chat-sys; do
            "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$m" --per-turn 2 --instr "$instr" --end "$END" \
              --sessions 1 --session-tag "$m:2-$s" --variant "vllm-omni BAGEL 2 帧（V2）" --model bagel \
              --out "$d/records.jsonl" | tail -1 || log "$m $instr 失败（继续）"
          done
        done
      done
      stop_started g6b2-vo; unset VLLM_OMNI_BAGEL_MAX_IMAGES ;;
    mstar)
      d="$BASE/mstar"
      start_with_retry g6b2-ms 1 "$d" -- scripts/serve_mstar_cuda.sh --name g6b2-ms --model bagel \
        --config configs/bagel_mstar_i2t.yaml --port 18503 || { log "M* 启动失败"; continue; }
      "$PY" -m bench.two_image_probe --server-dir "$d/server" --model bagel --n "$N_PROBE" --tag mstar \
        --out "$d/probe.jsonl" | tail -3
      stop_started g6b2-ms ;;
    *) log "未知段 $p" ;;
  esac
done
