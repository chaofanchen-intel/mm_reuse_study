#!/usr/bin/env bash
# v2 场景六：BAGEL-7B-MoT 在 B70（XPU）上复测指令只给一次、之后只推帧。
#   mstar  M* BAGEL（单卡）+ C7 /v1/video/stream；对照 chat-sys；另测每次 2 帧与预热。
#   vo     vLLM-Omni BAGEL（两卡）/v1/realtime、/v1/video/chat/stream；对照 chat-sys。
# 两框架主对比均为每秒 1 帧、每帧回答一次（Omni BAGEL 每个提示最多 1 张图）。
# M* 从 external/mstar-v2 加载完整 v2 补丁；C7 Rust 二进制可用 MSTAR_C7_SERVER 覆盖。
# 用法：scripts/run_g6_v2_bagel_xpu.sh（环境变量：EXP PHASES INSTRS SESSIONS END MODES_VO MODES_MS WAIT_HOURS）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_xpu.sh
EXP="${EXP:-g6-v2-bagel}"; PHASES="${PHASES:-mstar vo}"; INSTRS="${INSTRS:-short long xlong}"
SESSIONS="${SESSIONS:-3}"; END="${END:-20}"; WAIT_HOURS="${WAIT_HOURS:-12}"; GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
MODES_VO="${MODES_VO:-rt vws chat-sys}"; MODES_MS="${MODES_MS:-msess chat-sys msess:2 msess:2+W}"
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"

if [[ " $PHASES " == *" mstar "* ]]; then
  MSTAR_SOURCE_ROOT="${MSTAR_V2_ROOT:-$ROOT/external/mstar-v2}"
  C7_SERVER="${MSTAR_C7_SERVER:-$MSTAR_SOURCE_ROOT/rust/server/target/release/mstar-server}"
  [[ -f "$MSTAR_SOURCE_ROOT/rust/server/src/video_session.rs" && -x "$C7_SERVER" ]] || {
    echo "缺少已打 v2 补丁并构建的 M* worktree：$MSTAR_SOURCE_ROOT（见 docs/v2/DESIGN.md 第 8 节）" >&2
    exit 1
  }
  export PYTHONPATH="$MSTAR_SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export MSTAR_SERVER_BIN="$C7_SERVER" MSTAR_SOURCE_ROOT
fi

source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

run_matrix() {  # run_matrix SERVER_DIR OUT VARIANT MODES MODEL
  local sd="$1" out="$2" var="$3" modes="$4" model="$5" instr s m mode v2
  local -a warm pt
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for m in $modes; do
        mode="${m%+W}"; warm=(); [[ "$m" == *+W ]] && warm=(--prewarm)
        if [[ "$mode" == *:2 ]]; then mode="${mode%:2}"; pt=(--per-turn 2); v2="$var 2 帧"
        else pt=(--per-turn 1 --fps 1 --start 0 --scene-len 1); v2="$var"; fi
        "$PY" -m bench.instr_once --server-dir "$sd" --mode "$mode" "${warm[@]}" "${pt[@]}" \
          --instr "$instr" --end "$END" --sessions 1 --session-tag "$m-$s" --variant "$v2" \
          --model "$model" --out "$out" | tail -2 || log "$var $m $instr 失败（继续）"
      done
    done
  done
}

for p in $PHASES; do
  case "$p" in
    mstar)
      d="$BASE/mstar"
      mkdir -p "$d"
      (cd "$MSTAR_SOURCE_ROOT" && { git rev-parse HEAD; sha256sum "$ROOT/patches/v2/mstar-v0.3.0-v2.patch"; }) > "$d/tree.txt"
      start_with_retry g6b-ms 1 "$d" -- scripts/serve_mstar_xpu.sh --name g6b-ms --model bagel \
        --config configs/bagel_mstar_xpu_i2t.yaml --port 18503 || { log "M* 启动失败"; continue; }
      run_matrix "$d/server" "$d/records.jsonl" "M* BAGEL" "$MODES_MS" bagel
      stop_started g6b-ms ;;
    vo)
      d="$BASE/vllm-omni"
      start_with_retry g6b-vo 2 "$d" -- scripts/serve_vllm_omni_xpu.sh --name g6b-vo \
        --model ByteDance-Seed/BAGEL-7B-MoT --served-name bagel \
        --deploy-config configs/bagel_vllm_omni_xpu_audit.yaml --port 18504 --shim count \
        || { log "vLLM-Omni 启动失败"; continue; }
      run_matrix "$d/server" "$d/records.jsonl" "vLLM-Omni BAGEL" "$MODES_VO" bagel
      stop_started g6b-vo ;;
    *) log "未知段 $p" ;;
  esac
done