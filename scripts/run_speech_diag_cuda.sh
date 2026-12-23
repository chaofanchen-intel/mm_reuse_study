#!/usr/bin/env bash
# [诊断，开 --log-stats] 语音输出（2026-12-20）：静态画面多问题，文本输出与文本 + 语音输出，3 卡对 3 卡（Thinker TP2 + 第 3 卡放其余节点）。
#   STATE：ms-r4（M* 最终版：PCIe allreduce + 主机算位置，编码器 / Talker / Code2Wav 在第 3 卡）  vo（vLLM-Omni full3：阶段 0 TP2，阶段 1+2 在第 3 卡）
#   ARMS：  "<modalities>:<history>"，如 text:0 text,audio:0 text:2 text,audio:2（history = 帧之前放几条文本历史）
# 用法：STATE=ms-r4 ALLOWED_GPUS=4,5,6 PORT=18610 scripts/run_speech_static_cuda.sh
# 只在 ALLOWED_GPUS 里挑稳定空闲的卡；TP2 需要同一 NUMA 对（0/1、2/3、4/5、6/7）。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-speech-static}"; SESSIONS="${SESSIONS:-3}"; QUESTIONS="${QUESTIONS:-20}"
STATE="${STATE:?}"; PORT="${PORT:-18610}"; ARMS="${ARMS:-text:0 text,audio:0 text:2 text,audio:2}"
WAIT_HOURS=4; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
d="$BASE/$STATE"; mkdir -p "$d"
case $STATE in
  ms-r4)
    W="$ROOT/external/mstar-v2"
    export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$W/rust/server/target/release/mstar-server"
    unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_ENCODER_CACHE_SYNC
    export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_F1=1 MSTAR_F2=1 MSTAR_TOKEN_CACHE=1 MSTAR_KERNEL_TABLES="$ROOT/configs/kernel_tables" \
      MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_MEDIA_KEYS=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_A2=1
    # SPEECH_EAGER=0：Talker / Code2Wav 建 CUDA 图（5880 上原先因 Triton 核共享内存超限而关，M0）
    [[ "${SPEECH_EAGER:-1}" == 0 ]] && { unset MSTAR_SPEECH_NODES_EAGER; export MSTAR_SPEECH_MAX_CAPTURE_BS="${SPEECH_CAP_BS:-8}"; }
    side="M* 最终（3 卡）${SIDE_TAG:-}"
    start_with_retry sq-$STATE 3 "$d" -- scripts/serve_mstar_cuda.sh --name sq-$STATE --model qwen3_omni \
      --config configs/g6final/mstar_final_pcie.yaml --port $PORT --encoder-cache-mb 2048 --log-stats --timeout 3600 || exit 1 ;;
  vo)
    export VLLM_TUNED_CONFIG_FOLDER="$ROOT/configs/vllm_tuned" VLLM_OMNI_AUDIO_WARMUP=1; side="vLLM-Omni 最终（3 卡）"
    start_with_retry sq-$STATE 3 "$d" -- scripts/serve_vllm_omni_cuda.sh --name sq-$STATE \
      --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
      --deploy-config configs/qwen3omni_vllm_omni_full3.yaml --port $PORT --shim off || exit 1 ;;
esac
# 热身：一个短会话（文本 + 语音各一次），让编译、CUDA 图、语音节点都跑过
"$PY" -m bench.static_qa --server-dir "$d/server" --modalities text,audio --questions 3 --sessions 1 \
  --session-tag warmup --variant "$side 热身" --out "$d/records-warmup.jsonl" | tail -2
for arm in $ARMS; do
  mods="${arm%%:*}"; hist="${arm##*:}"
  "$PY" -m bench.static_qa --server-dir "$d/server" --modalities "$mods" --history "$hist" --questions "$QUESTIONS" \
    --sessions "$SESSIONS" --session-tag "sq-${mods//,/+}-h$hist" --variant "$side" --out "$d/records-${mods//,/+}-h$hist.jsonl" \
    > "$d/client-${mods//,/+}-h$hist.log" 2>&1
  log "$side $mods h$hist 完成"
done
stop_started sq-$STATE
log "完成 $STATE"
