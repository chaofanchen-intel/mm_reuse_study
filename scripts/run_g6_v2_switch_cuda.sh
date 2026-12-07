#!/usr/bin/env bash
# v2 场景六 + 中途换指令：第一次给指令 A，之后只推帧；第 7 次回答前只发新指令 B（不重发帧），第 14 次前换回 A。
#   A 报最新一帧的颜色，B 报冷暖（warm / cool / neutral），答案能看出换指令是否立即生效。
#   --nonce：指令前加会话名，换上的指令不会命中别的会话留下的缓存（真实场景里新指令一般是没见过的文本）；
#   换回 A 时同一会话里的 A 可能还在前缀缓存里。
#   换指令的方式：M* C7 session.update（补丁 C7 新增，待答帧保留）；vLLM-Omni /v1/realtime session.update（原生）；
#   vLLM-Omni /v1/video/chat/stream session.update（补丁 V3，上游只认开头一次 session.config）；聊天接口：客户端直接换文本（对照）。
# M* C7 开预热（+W）时，session.update 立即按新指令预热：[新指令 + 待答帧，没有则上一轮最后一帧]，max_tokens=1。
# 段：qms（M* v2 Qwen3-Omni）、qvo（vLLM-Omni Qwen3-Omni）、bms（M* BAGEL，每帧回答一次）、bvo（vLLM-Omni BAGEL，每帧回答一次）
# 用法：scripts/run_g6_v2_switch_cuda.sh   （环境变量：EXP PHASES INSTRS SESSIONS END SWITCH）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-v2-switch}"; PHASES="${PHASES:-qms qvo bms bvo}"; INSTRS="${INSTRS:-short long xlong}"
SESSIONS="${SESSIONS:-3}"; END="${END:-20}"; SWITCH="${SWITCH:-7,14}"; WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

run_matrix() {  # run_matrix SERVER_DIR OUT VARIANT MODES MODEL PER_TURN_ARGS...
  local sd="$1" out="$2" var="$3" modes="$4" model="$5" instr s m mode w; shift 5
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for m in $modes; do
        mode="${m%+W}"; w=""; [[ "$m" == *+W ]] && w="--prewarm"
        "$PY" -m bench.instr_once --server-dir "$sd" --mode "$mode" $w "$@" --instr "$instr" --end "$END" --sessions 1 \
          --switch "$SWITCH" --nonce --session-tag "sw-$m-$s" --variant "$var" --model "$model" --out "$out" | tail -1 \
          || log "$var $m $instr 失败（继续）"
      done
    done
  done
}
ONE=(--per-turn 1 --fps 1 --start 0 --scene-len 1)   # BAGEL：上游 vLLM-Omni 每个提示 1 张图

for p in $PHASES; do
  case "$p" in
    qms)   # 与 run_g6_v2_final_cuda.sh 相同：v2 干净检出 + 开关
      d="$BASE/mstar-qwen"; W="$ROOT/external/mstar-v2"
      ( export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$ROOT/external/mstar/rust/server/target/release/mstar-server"
        unset MSTAR_KERNEL_TABLES MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6
        export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096
        start_with_retry g6s-qms 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6s-qms --model qwen3_omni \
          --config configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml --port 18502 --encoder-cache-mb 2048 || exit 1
        run_matrix "$d/server" "$d/records.jsonl" "M* v2" "${MODES_QMS:-msess msess+W chat-sys}" qwen3_omni
        stop_started g6s-qms ) || log "qms 失败" ;;
    qvo)
      d="$BASE/vllm-omni-qwen"
      start_with_retry g6s-qvo 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6s-qvo \
        --model Qwen/Qwen3-Omni-30B-A3B-Instruct --served-name qwen3_omni \
        --deploy-config configs/qwen3omni_vllm_omni_thinker.yaml --port 18501 --shim count || { log "qvo 启动失败"; continue; }
      run_matrix "$d/server" "$d/records.jsonl" "vllm-omni (V3)" "rt vws chat-sys" qwen3_omni
      stop_started g6s-qvo ;;
    bms)
      d="$BASE/${BMS_DIR:-mstar-bagel}"
      start_with_retry g6s-bms 1 "$d" -- scripts/serve_mstar_cuda.sh --name g6s-bms --model bagel \
        --config configs/bagel_mstar_i2t.yaml --port 18503 || { log "bms 启动失败"; continue; }
      run_matrix "$d/server" "$d/records.jsonl" "M* BAGEL" "${MODES_BMS:-msess msess+W chat-sys}" bagel "${ONE[@]}"
      stop_started g6s-bms ;;
    bvo)
      d="$BASE/vllm-omni-bagel"
      start_with_retry g6s-bvo 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6s-bvo \
        --model ByteDance-Seed/BAGEL-7B-MoT --served-name bagel --deploy-config configs/bagel_vllm_omni_audit.yaml \
        --port 18504 --shim count || { log "bvo 启动失败"; continue; }
      run_matrix "$d/server" "$d/records.jsonl" "vllm-omni BAGEL (V3)" "rt vws chat-sys" bagel "${ONE[@]}"
      stop_started g6s-bvo ;;
    *) log "未知段 $p" ;;
  esac
done
