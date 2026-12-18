#!/usr/bin/env bash
# G6 v2 附：nsys 看一次回答里 GPU 实际在算多少（2026-12-16）。
#   服务在 nsys 会话里启动（MM_NSYS_SESSION，只挂上不采集）；先跑一个热身会话，再 nsys start → 一个会话 → nsys stop。
#   ms ：M* v2（--enable-nvtx）  ms2：M* v2 编码器独卡   vo：vLLM-Omni
#   会话：统一视频流 + 预热，很长指令（xlong），END 秒。之后用 scripts/probes/nsys_steps.py 分段。
# 用法：PHASES=ms ALLOWED_GPUS=5,6,7 scripts/run_g6_v2_nsys_cuda.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-v2-nsys}"; END="${END:-10}"; INSTR="${INSTR:-xlong}"; PHASES="${PHASES:-ms vo}"
WAIT_HOURS=2; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"
UNI="--vws-knobs --consume --history 0"

capture() {   # capture <dir> <session> <variant>
  local d="$1" sess="$2" v="$3"
  "$PY" -m bench.instr_once --server-dir "$d/server" --mode vws --instr "$INSTR" --end 6 --sessions 1 \
    --session-tag warm --variant "$v 热身" --out "$d/records-warm.jsonl" $UNI --prewarm | tail -1
  for w in "--prewarm" ""; do
    local tag=nowarm; [[ -n $w ]] && tag=warm
    nsys start --session="$sess" --output="$ROOT/$d/prof-$tag" --force-overwrite=true
    "$PY" -m bench.instr_once --server-dir "$d/server" --mode vws --instr "$INSTR" --end "$END" --sessions 1 \
      --session-tag "nsys-$tag" --variant "$v" --out "$d/records.jsonl" $UNI $w | tail -1
    nsys stop --session="$sess"
  done
}

for ph in $PHASES; do
  case $ph in
    ms|ms2)
      W="$ROOT/external/mstar-v2"
      export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$W/rust/server/target/release/mstar-server"
      unset MSTAR_KERNEL_TABLES MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6
      export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096
      cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml; name=g6-nsys-$ph; port=18532
      [[ $ph == ms2 ]] && { cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2.yaml; port=18534; }
      d="$BASE/mstar-$ph"; mkdir -p "$d"
      MM_NSYS_SESSION=mm-$ph MSTAR_EXTRA_ARGS=--enable-nvtx \
        start_with_retry $name 3 "$d" -- scripts/serve_mstar_cuda.sh --name $name --model qwen3_omni \
        --config $cfg --port $port --encoder-cache-mb 2048 || exit 1
      capture "$d" mm-$ph "M* nsys $ph"
      stop_started $name ;;
    vo)
      d="$BASE/vllm-omni"; mkdir -p "$d"; name=g6-nsys-vo
      MM_NSYS_SESSION=mm-vo start_with_retry $name 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name $name \
        --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
        --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18531 --shim count || exit 1
      capture "$d" mm-vo "vLLM-Omni nsys"
      stop_started $name ;;
  esac
done
