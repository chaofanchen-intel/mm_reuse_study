#!/usr/bin/env bash
# G6 v2 附：M* Thinker prefill 的 CUDA 图档位是否是“单步慢”的来源（2026-12-16）。
#   同一 M* v2 树（K1 表在包内），只换配置：bigstep（上游 2 的幂档位）对 bigstep_finebk（1024 内每 64 一档）。
#   第二版 fine2（2026-12-16 晚）：finebk 档位太多、rank 0 只捕获了 33/224 档，改为只在 320/384/640/704/768 加档。
#   bench.step_cost：不带缓存的一次 prefill（max_tokens 1），约 300 / 1300 / 2600 token 文本、1 / 2 张图，各 REPS 次 × 2 轮。
# 用法：ALLOWED_GPUS=5,6,7 scripts/run_g6_step_cost_buckets_cuda.sh；第三轮：EXP=g6-final-stepcost VARIANTS="native final"
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
source scripts/env_cuda.sh
EXP="${EXP:-g6-step-cost-buckets}"; REPS="${REPS:-10}"; WAIT_HOURS=2; GPU_BUSY_MIB=1000
PY="$ROOT/envs/mstar/bin/python"; BASE="results/$EXP/$MM_MACHINE"
source scripts/_queue_common.sh
W="$ROOT/external/mstar-v2"
export PYTHONPATH="$W${PYTHONPATH:+:$PYTHONPATH}" MSTAR_SERVER_BIN="$W/rust/server/target/release/mstar-server"
export MSTAR_SPEECH_NODES_EAGER=1
unset MSTAR_KERNEL_TABLES MSTAR_C1 MSTAR_C2 MSTAR_C4 MSTAR_C6 MSTAR_GROUP_IMAGES MSTAR_MEDIA_KEYS MSTAR_PREPROCESS_CACHE_MB MSTAR_MAX_MEDIA_FILES
for v in ${VARIANTS:-pow2 finebk}; do
  cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml
  [[ $v == finebk ]] && cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep_finebk.yaml
  [[ $v == fine2 ]] && cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep_fine2.yaml   # 只多 5 个档，捕获装得下
  [[ $v == enc2 ]] && cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2.yaml           # 编码器放第 3 卡，上游档位封顶 2048
  [[ $v == enc2fine ]] && cfg=configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_fine2.yaml  # 同上 + 加档（rank 0 只放 Thinker，装得下）
  # 第三轮（2026-12-17）：原生 = 上游配置（1024 页 KV）、无 5880 MoE 表；最终 = configs/g6final/mstar_final.yaml + MoE 表 + 前缀修复
  unset MSTAR_F1 MSTAR_F2
  [[ $v == native ]] && { cfg=configs/g6final/mstar_native.yaml; export MSTAR_F1=0; }
  [[ $v == final ]] && { cfg=configs/g6final/mstar_final.yaml; export MSTAR_F1=1 MSTAR_F2=1 MSTAR_TOKEN_CACHE=1 MSTAR_KERNEL_TABLES="$ROOT/configs/kernel_tables" \
    MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_MEDIA_KEYS=1 MSTAR_MAX_MEDIA_FILES=64; }
  [[ $v != final ]] && unset MSTAR_KERNEL_TABLES
  d="$BASE/mstar-$v"; mkdir -p "$d/server"
  start_with_retry g6sc-$v 3 "$d" -- scripts/serve_mstar_cuda.sh --name g6sc-$v --model qwen3_omni \
    --config $cfg --port 18542 --log-stats --timeout 3600 || exit 1
  for round in 1 2; do
    "$PY" -m bench.step_cost --base http://localhost:18542 --tag "mstar-$v" --reps "$REPS" --out "$BASE/mstar-$v.jsonl"
  done
  stop_started g6sc-$v
done
