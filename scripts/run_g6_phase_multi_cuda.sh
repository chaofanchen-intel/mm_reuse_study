#!/usr/bin/env bash
# G6 多路：受控到达相位（2026-12-21）。同一个服务依次跑几种"路数 + 各路相位偏移"，每种前后各存一份 /metrics。
#   STATE：ms-final-enc0-r4（M* 2 卡计算）ms-final-r4（M* 3 卡，编码器独占）ms-fused-r4（M* 编码与 Thinker 合成一个节点，2 卡计算）vo-final（vLLM-Omni 2 卡）
#          vo-final6（vLLM-Omni 2 卡 + realtime 补丁 V6 + 关闭 WebSocket 压缩，2026-12-21）
#   CONFIGS：空格分隔，每项 = 相位偏移列表（毫秒，逗号分隔，个数 = 路数）。默认：
#            "0" 单路；"0,0" 两路同步；"0,0,0" 三路同步；"0,333,667" 三路均匀错开
#   所有客户端共用同一个起点（--epoch，约 25 s 之后），每路再加自己的偏移，所以相位不取决于进程启动先后。
# 用法：STATE=vo-final ALLOWED_GPUS=4,5 PORT=18600 scripts/run_g6_phase_multi_cuda.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-phase-multi}"; INSTRS="${INSTRS:-xlong}"; SESSIONS="${SESSIONS:-3}"; END="${END:-20}"
CONFIGS="${CONFIGS:-0 0,0 0,0,0 0,333,667}"; ARMS="${ARMS:-vws+W}"; LOGSTATS="${LOGSTATS:-0}"
STATE="${STATE:?}"; PORT="${PORT:-18600}"; LEAD="${LEAD:-25}"
WAIT_HOURS=4; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
d="$BASE/${TAG:-$STATE}"; mkdir -p "$d"
# 服务名按 TAG 区分：同一 STATE 的不同配置可在不同卡组上同时跑，互不停掉对方（2026-12-21）
SNAME="g6ph-${TAG:-$STATE}"
# DIAG=1：导出 MM_DIAG_LOG（只在装了临时计时代码时有内容）；VO_SHIM=count：vLLM-Omni 引擎记 prefix_lookup（每个请求进调度的时刻）
[[ "${DIAG:-0}" == 1 ]] && export MM_DIAG_LOG="$ROOT/$d/diag.log"
UNI="--vws-knobs --consume --history 0"
LS=(); [[ "$LOGSTATS" == 1 ]] && LS=(--log-stats)

run_cfg() {   # run_cfg <variant> <mode> <instr> <session> <phases> [args...]
  local v="$1" m="$2" instr="$3" s="$4" ph="$5"; shift 5
  local phs=(${ph//,/ }) n=${#phs[@]} tag="p${ph//,/_}" epoch pids=() k
  epoch="$("$PY" -c "import time; print(time.time() + $LEAD)")"
  curl -s "http://127.0.0.1:$PORT/metrics" > "$d/metrics-$tag-$m-s$s-before.txt" 2>/dev/null
  for ((k = 0; k < n; k++)); do
    "$PY" -m bench.instr_once --server-dir "$d/server" --mode "$m" --instr "$instr" --end "$END" --sessions 1 \
      --epoch "$epoch" --phase-ms "${phs[$k]}" \
      --session-tag "$m-$tag-s$s-cam$k" --variant "$v" --out "$d/rec-$tag-c$k.jsonl" "$@" > "$d/client-$tag-c$k.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  curl -s "http://127.0.0.1:$PORT/metrics" > "$d/metrics-$tag-$m-s$s-after.txt" 2>/dev/null
  log "$v $m $instr 会话$s 相位 $ph 完成"
}
case $STATE in
  ms-*)
    W="$ROOT/external/mstar-v2"
    export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$W/rust/server/target/release/mstar-server"
    unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_ENCODER_CACHE_SYNC
    export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_F1=1 MSTAR_F2=1 MSTAR_TOKEN_CACHE=1 MSTAR_KERNEL_TABLES="$ROOT/configs/kernel_tables" \
      MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_MEDIA_KEYS=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_A2=1
    cfg=configs/g6final/mstar_final_pcie.yaml; side="M* 最终（3 卡）"
    [[ $STATE == ms-final-enc0-r4 ]] && { cfg=configs/g6final/mstar_final_enc0_pcie.yaml; side="M* 最终（2 卡计算）"; }
    # 编码与 Thinker 合成一个节点（M* 补丁 F3，2026-12-22）：两张 TP 卡各算一份编码
    [[ $STATE == ms-fused-r4 ]] && { cfg=configs/g6final/mstar_fused_pcie.yaml; export MSTAR_FUSE_VISION=1; side="M* 合并节点（2 卡计算）"; }
    start_with_retry $SNAME 3 "$d" -- scripts/serve_mstar_cuda.sh --name $SNAME --model qwen3_omni \
      --config $cfg --port $PORT --encoder-cache-mb 2048 --timeout 3600 "${LS[@]}" || exit 1 ;;
  vo-final|vo-final6)
    export VLLM_TUNED_CONFIG_FOLDER="$ROOT/configs/vllm_tuned"; side="vLLM-Omni 最终（2 卡）"
    [[ $STATE == vo-final6 ]] && { export VO_EXTRA_ARGS="--disable-websocket-compression"; side="vLLM-Omni 最终 realtime 改（2 卡）"; }
    start_with_retry $SNAME 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name $SNAME \
      --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
      --deploy-config "${VO_CFG:-configs/qwen3omni_vllm_omni_thinker.yaml}" --port $PORT --shim "${VO_SHIM:-off}" || exit 1 ;;
esac
"$PY" -m bench.instr_once --server-dir "$d/server" --mode chat-sys --instr short --end 4 --sessions 1 \
  --session-tag warmup --variant "$side 热身" --out "$d/records-warmup.jsonl" | tail -1
for instr in $INSTRS; do
  for ((s = 0; s < SESSIONS; s++)); do
    for ph in $CONFIGS; do
      for arm in $ARMS; do
        case "$STATE:$arm" in
          vo-final:rt+W) run_cfg "$side" rt "$instr" "$s" "$ph" --single-render --prewarm ;;
          vo-final6:rt+W) run_cfg "$side" rt "$instr" "$s" "$ph" --single-render --prewarm --decode-on-arrival --slim-echo --size-cache ;;
          *:vws+W) run_cfg "$side" vws "$instr" "$s" "$ph" $UNI --prewarm ;;
          *:rt+W)  run_cfg "$side" rt "$instr" "$s" "$ph" --prewarm ;;
          *:chat-sys) run_cfg "$side" chat-sys "$instr" "$s" "$ph" ;;
        esac
      done
    done
  done
done
stop_started $SNAME
log "完成 $STATE"
