#!/usr/bin/env bash
# v2 场景六中途换指令：B70 XPU 上只跑 BAGEL（M* 与 vLLM-Omni）。
# 用法：scripts/run_g6_v2_switch_xpu.sh（可覆盖 EXP PHASES INSTRS SESSIONS END SWITCH）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_xpu.sh
EXP="${EXP:-g6-v2-switch}"; PHASES="${PHASES:-bms bvo}"; INSTRS="${INSTRS:-short long xlong}"
SESSIONS="${SESSIONS:-3}"; END="${END:-20}"; SWITCH="${SWITCH:-7,14}"
WAIT_HOURS="${WAIT_HOURS:-12}"; GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
ALLOWED_GPUS="${ALLOWED_GPUS:-1,2}"
MODES_BMS="${MODES_BMS:-msess msess+W chat-sys}"; MODES_BVO="${MODES_BVO:-rt vws chat-sys}"
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
MSTAR_SOURCE_ROOT="${MSTAR_V2_ROOT:-$ROOT/external/mstar-v2}"
C7_SERVER="${MSTAR_C7_SERVER:-$MSTAR_SOURCE_ROOT/rust/server/target/release/mstar-server}"
VLLM_OMNI_SOURCE_ROOT="${VLLM_OMNI_SOURCE_ROOT:-$ROOT/external/vllm-omni}"
ONE=(--per-turn 1 --fps 1 --start 0 --scene-len 1)

if [[ " $PHASES " == *" bms "* ]]; then
  C7_SOURCE="$MSTAR_SOURCE_ROOT/rust/server/src/video_session.rs"
  [[ -f "$C7_SOURCE" ]] && rg -q '"session.update" =>' "$C7_SOURCE" || {
    echo "M* C7 session.update handler missing from $C7_SOURCE" >&2; exit 1;
  }
  [[ -x "$C7_SERVER" ]] || { echo "M* C7 server binary missing: $C7_SERVER" >&2; exit 1; }
  if [[ "$C7_SOURCE" -nt "$C7_SERVER" ]]; then
    (cd "$MSTAR_SOURCE_ROOT/rust/server" && cargo build --release) || exit 1
  fi
  export PYTHONPATH="$MSTAR_SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export MSTAR_SERVER_BIN="$C7_SERVER" MSTAR_SOURCE_ROOT
fi

if [[ " $PHASES " == *" bvo "* ]]; then
  VWS_SOURCE="$VLLM_OMNI_SOURCE_ROOT/vllm_omni/entrypoints/openai/video_stream_base.py"
  [[ -f "$VWS_SOURCE" ]] && rg -q 'elif msg_type == "session.update"' "$VWS_SOURCE" || {
    echo "vLLM-Omni V3 session.update handler missing from $VWS_SOURCE" >&2; exit 1;
  }
fi

source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

run_matrix() {  # SERVER_DIR OUT LOG_DIR VARIANT MODES MODEL
  local sd="$1" out="$2" logs="$3" var="$4" modes="$5" model="$6"
  local instr s m mode log_file
  local -a warm
  mkdir -p "$logs"
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for m in $modes; do
        mode="${m%+W}"; warm=()
        [[ "$m" == *+W ]] && warm=(--prewarm)
        log_file="$logs/${m}-${instr}-s${s}.log"
        if "$PY" -m bench.instr_once --server-dir "$sd" --mode "$mode" "${warm[@]}" "${ONE[@]}" \
          --instr "$instr" --end "$END" --sessions 1 --switch "$SWITCH" --nonce \
          --session-tag "sw-$m-$s" --variant "$var" --model "$model" --out "$out" >"$log_file" 2>&1; then
          tail -1 "$log_file"
        else
          tail -n 25 "$log_file" >&2
          log "$var $m $instr session $s 失败（继续）"
        fi
      done
    done
  done
}

for p in $PHASES; do
  case "$p" in
    bms)
      d="$BASE/mstar-bagel"; mkdir -p "$d"
      (cd "$MSTAR_SOURCE_ROOT" && git rev-parse HEAD && sha256sum \
        "$ROOT/patches/v2/mstar-v0.3.0-v2.patch" "$C7_SOURCE") > "$d/tree.txt"
      start_with_retry g6sw-bms 1 "$d" -- scripts/serve_mstar_xpu.sh --name g6sw-bms --model bagel \
        --config configs/bagel_mstar_xpu_i2t.yaml --port 18503 || { log "bms 启动失败"; continue; }
      run_matrix "$d/server" "$d/records.jsonl" "$d/logs" "M* BAGEL B70 XPU" "$MODES_BMS" bagel
      stop_started g6sw-bms ;;
    bvo)
      d="$BASE/vllm-omni-bagel"; mkdir -p "$d"
      (cd "$VLLM_OMNI_SOURCE_ROOT" && git rev-parse HEAD && sha256sum \
        "$ROOT/patches/v2/vllm-omni-v0.34.0-v2.patch" "$VWS_SOURCE") > "$d/tree.txt"
      PYTHONPATH="$VLLM_OMNI_SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
        start_with_retry g6sw-bvo 2 "$d" -- scripts/serve_vllm_omni_xpu.sh --name g6sw-bvo \
        --model ByteDance-Seed/BAGEL-7B-MoT --served-name bagel \
        --deploy-config configs/bagel_vllm_omni_xpu_audit.yaml --port 18504 --shim count \
        || { log "bvo 启动失败"; continue; }
      run_matrix "$d/server" "$d/records.jsonl" "$d/logs" "vLLM-Omni BAGEL B70 XPU" "$MODES_BVO" bagel
      stop_started g6sw-bvo ;;
    *) log "未知段 $p（B70 switch runner 只支持 bms、bvo）" ;;
  esac
done

summary_files=()
[[ -s "$BASE/mstar-bagel/records.jsonl" ]] && summary_files+=("$BASE/mstar-bagel/records.jsonl")
[[ -s "$BASE/vllm-omni-bagel/records.jsonl" ]] && summary_files+=("$BASE/vllm-omni-bagel/records.jsonl")
if ((${#summary_files[@]})); then
  "$PY" -m bench.switch_summary "${summary_files[@]}" --json "$BASE/summary.json"
fi