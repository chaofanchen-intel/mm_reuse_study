#!/usr/bin/env bash
# G6 第三轮（2026-12-17）：两边只分“原生”和“最终版”，同一客户端（bench/instr_once）、同一节奏
# （每 0.5 s 一帧，第 2k+1 帧一到就回答，每次正好 2 帧）。
#
#   STATE（每次跑一个）：
#     ms-native        M* 原生：上游代码行为 + 上游配置（configs/g6final/mstar_native.yaml，TP2 前缀缓存默认关）。
#                      只有聊天接口（上游没有视频流；realtime 只收音频）。MSTAR_SPEECH_NODES_EAGER=1 只为在 5880 上能启动。
#     ms-native-prefix M* 原生 + 打开前缀缓存（一行配置）：复现长指令崩溃。只有聊天接口。
#     ms-final         M* 最终版：configs/g6final/mstar_final.yaml + 全部代码改动（patches/g6final/）。
#     ms-final-nccl    同上，allreduce 用 NCCL（对照）
#     ms-final-syncenc 同上，编码器输出缓存用旧的同步存储（对照）
#     vo-native        vLLM-Omni 原生（补丁的开关全关 = 上游行为；无 MoE 表）：视频流原生、realtime 原生、聊天
#     vo-final         vLLM-Omni 最终版：视频流取走帧 ±预热、realtime 单遍渲染 ±预热、聊天；RTX 5880 MoE 表
#     vo-final6        vo-final + realtime 补丁 V6（图像条目一到就解码、回送不带图片、历史大小缓存）+ 关闭 WebSocket 压缩（2026-12-21）
#                      WSCOMP=on 保留压缩（只为拆分各项的作用）。额外臂：rt+W5（只有 V5）、rt+Wslim、rt+Wdec
#   ARMS：要跑的接口（默认按 STATE 全跑）：vws vws+W rt rt+W chat
#   VO_SHIM=count|time：vLLM-Omni 开测量 shim（server/shim.log，默认 off）；DIAG=1：导出 MM_DIAG_LOG=$d/diag.log（只在打了临时计时补丁时有内容）
#   Thinker 的两张卡要在同一 NUMA 节点（本机 0/1、2/3、4/5、6/7），ALLOWED_GPUS 按 “Thinker 两张 + 编码器一张” 给。
# 用法：STATE=ms-final ALLOWED_GPUS=0,1,6 PORT=18570 scripts/run_g6_final_cuda.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-final}"; INSTRS="${INSTRS:-short long xlong}"; SESSIONS="${SESSIONS:-3}"; END="${END:-20}"
STATE="${STATE:?STATE=ms-native|ms-native-prefix|ms-final|ms-final-nccl|ms-final-syncenc|vo-native|vo-final|vo-final6}"
PORT="${PORT:-18570}"; LOG_STATS="${LOG_STATS:-1}"; TAG="${TAG:-$STATE}"
WAIT_HOURS=4; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
d="$BASE/$TAG"; mkdir -p "$d"
[[ "${DIAG:-0}" == 1 ]] && export MM_DIAG_LOG="$ROOT/$d/diag.log"

UNI="--vws-knobs --consume --history 0"
run() {   # run <variant> <mode> <instr> <s> [args...]
  local v="$1" m="$2" instr="$3" s="$4"; shift 4
  "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$m" --instr "$instr" --end "$END" --sessions 1 \
    --session-tag "$m-$s" --variant "$v" --out "$d/records.jsonl" "$@" | tail -1
}

case $STATE in
  ms-*)
    W="$ROOT/external/mstar-v2"
    export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$W/rust/server/target/release/mstar-server"
    unset MSTAR_KERNEL_TABLES MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_GROUP_IMAGES MSTAR_MEDIA_KEYS \
      MSTAR_PREPROCESS_CACHE_MB MSTAR_MAX_MEDIA_FILES MSTAR_F2 MSTAR_ENCODER_CACHE_SYNC MSTAR_TOKEN_CACHE
    export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_PREPROCESS_LOG="$ROOT/$d/server-preprocess.log"
    enc=() ; extra=()
    [[ $LOG_STATS == 1 ]] && extra+=(--log-stats)
    case $STATE in
      ms-native|ms-native-prefix)
        export MSTAR_F1=0
        cfg=configs/g6final/mstar_native.yaml; [[ $STATE == ms-native-prefix ]] && cfg=configs/g6final/mstar_native_prefix.yaml
        side="M* 原生"; [[ $STATE == ms-native-prefix ]] && side="M* 原生+前缀缓存"
        ARMS="${ARMS:-chat}" ;;
      ms-final*)
        export MSTAR_F1=1 MSTAR_F2=1 MSTAR_TOKEN_CACHE=1 MSTAR_KERNEL_TABLES="$ROOT/configs/kernel_tables" \
          MSTAR_GROUP_IMAGES=${MS_GROUP:-16} MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_MEDIA_KEYS=1 MSTAR_MAX_MEDIA_FILES=64
        enc=(--encoder-cache-mb 2048)
        cfg=configs/g6final/mstar_final.yaml; side="M* 最终"
        [[ $STATE == ms-final-nccl ]] && { cfg=configs/g6final/mstar_final_nccl.yaml; side="M* 最终(NCCL)"; }
        [[ $STATE == ms-final-syncenc ]] && { export MSTAR_ENCODER_CACHE_SYNC=1; side="M* 最终(同步存编码)"; }
        [[ -n "${MS_CFG:-}" ]] && cfg="$MS_CFG"
        [[ -n "${MS_SIDE:-}" ]] && side="$MS_SIDE"
        ARMS="${ARMS:-vws vws+W rt rt+W chat}" ;;
    esac
    start_with_retry g6f-$TAG 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6f-$TAG --model qwen3_omni \
      --config $cfg --port $PORT "${enc[@]}" "${extra[@]}" --timeout 3600 || exit 1 ;;
  vo-*)
    if [[ $STATE == vo-final* ]]; then export VLLM_TUNED_CONFIG_FOLDER="$ROOT/configs/vllm_tuned"; side="vLLM-Omni 最终"
    else unset VLLM_TUNED_CONFIG_FOLDER; side="vLLM-Omni 原生"; fi
    if [[ $STATE == vo-final6 && "${WSCOMP:-off}" == off ]]; then
      export VO_EXTRA_ARGS="${VO_EXTRA_ARGS:+$VO_EXTRA_ARGS }--disable-websocket-compression"; side="vLLM-Omni 最终（realtime 改）"
    fi
    ARMS="${ARMS:-vws vws+W rt rt+W chat}"
    [[ -n "${VO_SIDE:-}" ]] && side="$VO_SIDE"
    [[ $STATE == vo-native ]] && ARMS="${ARMS_NATIVE:-vws rt chat}"
    start_with_retry g6f-$TAG 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6f-$TAG \
      --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
      --deploy-config "${VO_CFG:-configs/qwen3omni_vllm_omni_thinker.yaml}" --port $PORT --shim "${VO_SHIM:-off}" || exit 1 ;;
esac

# 热身一个会话（不计入）：编译、首次捕获、缓存
"$PY" -m bench.instr_once --server-dir "$d/server" --mode chat-sys --instr short --end 4 --sessions 1 \
  --session-tag warmup --variant "$side 热身" --out "$d/records-warmup.jsonl" | tail -1

for instr in $INSTRS; do
  for ((s = 0; s < SESSIONS; s++)); do
    for arm in $ARMS; do
      case "$STATE:$arm" in
        vo-native:vws) run "$side" vws "$instr" "$s" ;;                       # 原生：预热总开、滑动缓冲、2 条历史
        vo-native:rt)  run "$side" rt "$instr" "$s" ;;                        # 原生：渲染两遍、无预热
        vo-final:rt)   run "$side" rt "$instr" "$s" --single-render ;;
        vo-final:rt+W) run "$side" rt "$instr" "$s" --single-render --prewarm ;;
        vo-final6:rt)   run "$side" rt "$instr" "$s" --single-render --decode-on-arrival --slim-echo --size-cache ;;
        vo-final6:rt+W) run "$side" rt "$instr" "$s" --single-render --decode-on-arrival --slim-echo --size-cache --prewarm ;;
        *:rt+W5)    run "$side" rt "$instr" "$s" --single-render --prewarm --arm rt+W5 ;;
        *:rt+Wslim) run "$side" rt "$instr" "$s" --single-render --prewarm --slim-echo --arm rt+Wslim ;;
        *:rt+Wdec)  run "$side" rt "$instr" "$s" --single-render --prewarm --decode-on-arrival --arm rt+Wdec ;;
        *:vws)   run "$side" vws "$instr" "$s" $UNI ;;
        *:vws+W) run "$side" vws "$instr" "$s" $UNI --prewarm ;;
        *:rt)    run "$side" rt "$instr" "$s" ;;
        *:rt+W)  run "$side" rt "$instr" "$s" --prewarm ;;
        *:chat)  run "$side" chat-sys "$instr" "$s" ;;
      esac
    done
  done
done
stop_started g6f-$TAG
log "完成 $TAG"
