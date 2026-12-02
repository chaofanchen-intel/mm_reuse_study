#!/usr/bin/env bash
# v2 场景六用 BAGEL-7B-MoT（image→text）：指令只发一次，之后客户端只推帧，后续回答沿用最初的指令。
#   mstar  M* BAGEL（configs/bagel_mstar_i2t.yaml，1 卡）+ C7 会话接口 /v1/video/stream：msess、msess --prewarm；
#          对照 chat-sys（聊天接口，指令每次重发、只带新帧）
#   vo     vLLM-Omni BAGEL（configs/bagel_vllm_omni_audit.yaml，前缀缓存开，2 卡）：/v1/realtime（rt）、
#          /v1/video/chat/stream（vws）；对照 chat-sys
# vLLM-Omni 的 BAGEL 每个提示最多 1 张图（OmniBagelProcessingInfo.get_supported_mm_limits → image: 1，2026-12-02 冒烟三种
# 接口都报 "At most 1 image(s)"），所以两框架都按“每秒 1 帧、每帧回答一次”比（--per-turn 1 --fps 1 --start 0 --scene-len 1）。
# M* 另测每次 2 帧（与 Qwen 相同的 2 fps、每秒一次）：做法名带 :2，预热带 +W。
# 某个做法不支持（报错）时只记录，不中断其他做法。
# 用法：scripts/run_g6_v2_bagel_cuda.sh   （环境变量：EXP PHASES INSTRS SESSIONS END MODES_VO MODES_MS AFTER_PID）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-v2-bagel}"; PHASES="${PHASES:-mstar vo}"; INSTRS="${INSTRS:-short long xlong}"
SESSIONS="${SESSIONS:-3}"; END="${END:-20}"; WAIT_HOURS=12; GPU_BUSY_MIB=1000
MODES_VO="${MODES_VO:-rt vws chat-sys}"; MODES_MS="${MODES_MS:-msess chat-sys msess:2 msess:2+W}"
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

# 前一个实验跑完再开始（避免两组同时测，互相干扰）
if [[ -n "${AFTER_PID:-}" ]]; then
  while kill -0 "$AFTER_PID" 2>/dev/null; do sleep 30; done
fi

run_matrix() {  # run_matrix SERVER_DIR OUT VARIANT MODES MODEL
  local sd="$1" out="$2" var="$3" modes="$4" model="$5" instr s m w mode v2 pt
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for m in $modes; do
        mode="${m%+W}"; w=""; [[ "$m" == *+W ]] && w="--prewarm"
        if [[ "$mode" == *:2 ]]; then mode="${mode%:2}"; pt=(--per-turn 2); v2="$var 2 帧"
        else pt=(--per-turn 1 --fps 1 --start 0 --scene-len 1); v2="$var"; fi
        "$PY" -m bench.instr_once --server-dir "$sd" --mode "$mode" $w "${pt[@]}" --instr "$instr" --end "$END" --sessions 1 \
          --session-tag "$m-$s" --variant "$v2" --model "$model" --out "$out" | tail -2 \
          || log "$var $m $instr 失败（继续）"
      done
    done
  done
}

for p in $PHASES; do
  case "$p" in
    mstar)
      d="$BASE/mstar"
      start_with_retry g6b-ms 1 "$d" -- scripts/serve_mstar_cuda.sh --name g6b-ms --model bagel \
        --config configs/bagel_mstar_i2t.yaml --port 18503 || { log "M* 启动失败"; continue; }
      run_matrix "$d/server" "$d/records.jsonl" "M* BAGEL" "$MODES_MS" bagel
      stop_started g6b-ms ;;
    vo)
      d="$BASE/vllm-omni"
      start_with_retry g6b-vo 2 "$d" -- scripts/serve_vllm_omni_cuda.sh --name g6b-vo \
        --model ByteDance-Seed/BAGEL-7B-MoT --served-name bagel --deploy-config configs/bagel_vllm_omni_audit.yaml \
        --port 18504 --shim count || { log "vLLM-Omni 启动失败"; continue; }
      run_matrix "$d/server" "$d/records.jsonl" "vllm-omni BAGEL" "$MODES_VO" bagel
      stop_started g6b-vo ;;
    *) log "未知段 $p" ;;
  esac
done
