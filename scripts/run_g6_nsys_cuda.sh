#!/usr/bin/env bash
# G6 第三轮（2026-12-17）：nsys 2026.6.1 看一次回答里 GPU 在算什么、主机在等什么。
#   服务在 nsys 会话里启动（只挂上不采集）；先跑一个热身会话，再 nsys start → 一个会话 → nsys stop。
#   会话：视频流 /v1/video/chat/stream，取走帧、无历史，预热开 / 关，xlong 指令，END 秒。
#   PHASES：ms-final（configs/g6final/mstar_final.yaml + 全部代码改动）ms-pow2（编码器与 Thinker rank 0 同卡，上游 2 的幂档位）ms-enc2fine（编码器放第 3 卡 + 细档位）vo（vLLM-Omni + MoE 表）
#   采完：$NSYS export --type sqlite；分段用 scripts/probes/nsys_turns.py。
# 用法：PHASES=ms-pow2 ALLOWED_GPUS=0,1,2 scripts/run_g6_nsys_cuda.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-nsys}"; END="${END:-10}"; INSTR="${INSTR:-xlong}"; PHASES="${PHASES:-ms-pow2 vo}"
MS_CFG="${MS_CFG:-}"; MS_ENV="${MS_ENV:-}"
WAIT_HOURS=2; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"
UNI="--vws-knobs --consume --history 0"

capture() {   # capture <dir> <session> <variant>
  local d="$1" sess="$2" v="$3"
  "$PY" -m bench.instr_once --server-dir "$d/server" --mode vws --instr "$INSTR" --end 6 --sessions 1 \
    --session-tag warm --variant "$v 热身" --out "$d/records-warmup.jsonl" $UNI --prewarm | tail -1
  for w in "--prewarm" ""; do
    local tag=nowarm; [[ -n $w ]] && tag=warm
    "$NSYS" start --session="$sess" --output="$ROOT/$d/prof-$tag" --force-overwrite=true
    "$PY" -m bench.instr_once --server-dir "$d/server" --mode vws --instr "$INSTR" --end "$END" --sessions 1 \
      --session-tag "nsys-$tag" --variant "$v" --out "$d/records-$tag.jsonl" $UNI $w | tail -1
    "$NSYS" stop --session="$sess"
    "$NSYS" export --type sqlite --force-overwrite=true -o "$ROOT/$d/prof-$tag.sqlite" "$ROOT/$d/prof-$tag.nsys-rep" >/dev/null
  done
}

for ph in $PHASES; do
  case $ph in
    ms-*)
      W="$ROOT/external/mstar-v2"
      export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$W/rust/server/target/release/mstar-server"
      unset MSTAR_KERNEL_TABLES MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6
      export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096
      [[ -n $MS_ENV ]] && export $MS_ENV
      case $ph in
        ms-pow2) cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml; port=18560 ;;
        ms-enc2fine) cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_fine2.yaml; port=18561 ;;
        ms-final) cfg=configs/g6final/mstar_final.yaml; port=18562
          export MSTAR_F2=1 MSTAR_TOKEN_CACHE=1 MSTAR_KERNEL_TABLES="$ROOT/configs/kernel_tables" ;;
        *) cfg="$MS_CFG"; port=18564 ;;
      esac
      name=g6-nsys-$ph; d="$BASE/$ph"; mkdir -p "$d"
      MM_NSYS_SESSION=mm-$ph MSTAR_EXTRA_ARGS=--enable-nvtx \
        start_with_retry $name 3 "$d" -- scripts/serve_mstar_cuda.sh --name $name --model qwen3_omni \
        --config $cfg --port $port --encoder-cache-mb 2048 --log-stats || exit 1
      capture "$d" mm-$ph "M* $ph"
      stop_started $name ;;
    vo)
      d="$BASE/vllm-omni"; mkdir -p "$d"; name=g6-nsys-vo
      export VLLM_TUNED_CONFIG_FOLDER="$ROOT/configs/vllm_tuned"
      MM_NSYS_SESSION=mm-vo start_with_retry $name 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name $name \
        --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
        --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18563 || exit 1
      capture "$d" mm-vo "vLLM-Omni"
      stop_started $name ;;
  esac
done
