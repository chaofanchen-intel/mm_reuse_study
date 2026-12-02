#!/usr/bin/env bash
# v2：场景六（指令只给一次、之后只推帧）里哪些 M* 改动有用。C7 会话接口 + 大步配置（每步预算 16384，避开原生 TP2 前缀缓存崩溃）为底，逐项叠加：
#   a0 只有 C7（M0：5880 上 Talker 不建图），不读 moe_gemm 表
#   a  只有 C7 + 本研究调出的 RTX 5880 moe_gemm 表（configs/kernel_tables；b c d 都读）
#   b  + M1 编码器输出缓存
#   c  + M3 相邻图合成一个 walk、M3b 预处理缓存、M4 键随图发送与文件记忆
#   d  + C1 前缀租约覆盖的图不编码、C2 提前编码（开头文本单独成步）
# 每种测 预热 / 不预热，指令 short long xlong，每格 SESSIONS 个会话。
# 用法：scripts/run_g6_v2_ablation_cuda.sh   （环境变量：EXP VARIANTS INSTRS SESSIONS END WARMS）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-v2-ablation}"; VARIANTS="${VARIANTS:-a0 a b c d}"; INSTRS="${INSTRS:-short long xlong}"
SESSIONS="${SESSIONS:-3}"; END="${END:-20}"; WAIT_HOURS=12; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
mkdir -p "$BASE"; echo $$ > "$BASE/run.pid"

for v in $VARIANTS; do
  unset MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_GROUP_IMAGES MSTAR_MEDIA_KEYS MSTAR_PREPROCESS_CACHE_MB MSTAR_MAX_MEDIA_FILES
  export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_KERNEL_TABLES="$ROOT/configs/kernel_tables"
  config=configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml; extra=()
  case "$v" in
    a0) unset MSTAR_KERNEL_TABLES ;;
    a) ;;
    b) extra=(--encoder-cache-mb 2048) ;;
    c|d) extra=(--encoder-cache-mb 2048)
       export MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096
       [[ "$v" == d ]] && { export MSTAR_C1=1 MSTAR_C2=1; config=configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_c2.yaml; } ;;
    *) log "未知变体 $v"; continue ;;
  esac
  d="$BASE/$v"
  start_with_retry "g6v2-$v" 3 "$d" -- scripts/serve_mstar_cuda.sh --name "g6v2-$v" --model qwen3_omni \
    --config "$config" --port 18502 "${extra[@]}" || { log "$v 启动失败"; continue; }
  for instr in $INSTRS; do
    for ((s = 0; s < SESSIONS; s++)); do
      for w in ${WARMS-"" "--prewarm"}; do
        "$PY" -m bench.instr_once --server-dir "$d/server" --mode msess $w --instr "$instr" --end "$END" --sessions 1 \
          --session-tag "msess$w-$s" --variant "M* C7 $v" --out "$d/records.jsonl" | tail -1
      done
    done
  done
  stop_started "g6v2-$v"
done
