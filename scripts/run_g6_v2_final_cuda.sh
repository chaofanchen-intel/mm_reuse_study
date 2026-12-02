#!/usr/bin/env bash
# v2 最终验证：上游 v0.3.0 + patches/v2/mstar-v0.3.0-v2.patch（M0 M1 M3 M3b M4 C7 K1）的干净检出，跑场景六。
#   检出在 external/mstar-v2（git worktree），用 PYTHONPATH 让它先于 envs/mstar 里指向 external/mstar 的可编辑安装；
#   Rust 前端用 external/mstar 编好的 mstar-server（C7 源码与 v2 逐字节相同）。
#   moe_gemm 表从包内读（K1），不设 MSTAR_KERNEL_TABLES。开关同消融的 c。
# 用法：scripts/run_g6_v2_final_cuda.sh   （环境变量：EXP INSTRS SESSIONS END AFTER_PID）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-v2}"; INSTRS="${INSTRS:-short long xlong}"; SESSIONS="${SESSIONS:-3}"; END="${END:-20}"
WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"; d="$BASE/mstar-v2"
source scripts/_queue_common.sh
mkdir -p "$d"; echo $$ > "$BASE/run.pid"
if [[ -n "${AFTER_PID:-}" ]]; then while kill -0 "$AFTER_PID" 2>/dev/null; do sleep 30; done; fi

W="$ROOT/external/mstar-v2"
[[ -f "$W/mstar/kernels/tables/moe_gemm/NVIDIA_RTX_5880_Ada_Generation.json" ]] || { log "缺 $W（见 docs/v2/DESIGN.md 第 8 节）"; exit 1; }
export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$ROOT/external/mstar/rust/server/target/release/mstar-server"
unset MSTAR_KERNEL_TABLES MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6
export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096
( cd "$W" && git rev-parse HEAD && git diff HEAD --stat | tail -1 && sha1sum "$ROOT/patches/v2/mstar-v0.3.0-v2.patch" ) > "$d/tree.txt"
start_with_retry g6-v2 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6-v2 --model qwen3_omni \
  --config configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml --port 18502 --encoder-cache-mb 2048 || exit 1
grep -m2 "kernel table" "$d/server/server.log" | tee -a "$d/tree.txt"
for instr in $INSTRS; do
  for ((s = 0; s < SESSIONS; s++)); do
    for w in "" "--prewarm"; do
      "$PY" -m bench.instr_once --server-dir "$d/server" --mode msess $w --instr "$instr" --end "$END" --sessions 1 \
        --session-tag "msess$w-$s" --variant "M* v2" --out "$d/records.jsonl" | tail -1
    done
  done
done
stop_started g6-v2
