#!/usr/bin/env bash
# C6 逐字对照 + 同步后冒烟：同一组固定会话名（帧相同）分别在 M* C6 与 C4 服务上跑（长指令，head/tail × 预热与否），
# 按 (位置, 预热, 帧数, 任务) 对齐比较回答文本。结果在 results/g5-long/5880/exact/。
#
# 用法：scripts/run_g5_exact_cuda.sh   （环境变量：ALLOWED_GPUS WAIT_HOURS）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/env_cuda.sh
WAIT_HOURS="${WAIT_HOURS:-12}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/g5-long/$MM_MACHINE/exact"
source scripts/_queue_common.sh
MON="--period 1 --start 2 --change 14 --end 24 --max-tokens 8 --instr long --c4"
mkdir -p "$BASE"

for var in C6 C4; do
  c6=0; [[ "$var" == C6 ]] && c6=1
  export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_MAX_MEDIA_FILES=64 MSTAR_MEDIA_KEYS=1 MSTAR_GROUP_IMAGES=16 \
    MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_C1=1 MSTAR_C2=1 MSTAR_C4=1 MSTAR_C6="$c6"
  d="$BASE/mstar-$var"
  start_with_retry "g5x-$var" 3 "$d" -- scripts/serve_mstar_cuda.sh --name "g5x-$var" --model qwen3_omni \
    --config configs/qwen3omni_mstar_thinker_tp2_bigstep_enc2_c2.yaml --port 18502 --encoder-cache-mb 2048 || exit 1
  for w in "" "--warm"; do
    for pos in head tail; do
      "$PY" -m bench.monitor --server-dir "$d/server" --text-pos $pos $MON $w --sessions 1 --variant "M* $var" \
        --name "exact-$pos${w:+-w}" --out "$d/records.jsonl" || exit 1
    done
  done
  stop_started "g5x-$var"
done

"$PY" - "$BASE" <<'EOF'
import json, sys
base = sys.argv[1]
def load(v):
    out = {}
    for line in open(f"{base}/mstar-{v}/records.jsonl"):
        r = json.loads(line)
        if "_meta" in r:
            continue
        for q in r["requests"]:
            out[(r["text_pos"], q["n_frames"], q["text_idx"])] = q["text"]
    return out
a, b = load("C6"), load("C4")
common = sorted(set(a) & set(b))
diff = [k for k in common if a[k] != b[k]]
print(f"对齐的请求 {len(common)} 个，回答不同 {len(diff)} 个")
for k in diff:
    print(" ", k, repr(a[k]), "vs", repr(b[k]))
EOF
