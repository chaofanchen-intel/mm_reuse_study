#!/usr/bin/env bash
# 探针：M* 的"图像结束处的半页"缓存是否取决于 KV 池有无空闲页。
# 新启动的服务（池子空）先跑 980 的 Q 臂，看前缀命中是否从 4919（带半页）变成 4864（停在页边界）。
# kv/manager.py 的 _cache_image_end 只从空闲页取一页，不为它淘汰整页。
# 用法：scripts/probes/image_end_pool.sh   （B70：env_xpu；5880：MM_PLATFORM=cuda，配置用 configs/bagel_mstar_i2t.yaml）
# 环境变量：CONFIG SESSIONS ALLOWED_GPUS
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
if [[ "${MM_PLATFORM:-xpu}" == xpu ]]; then
  source scripts/env_xpu.sh; SERVE=scripts/serve_mstar_xpu.sh; CONFIG="${CONFIG:-configs/bagel_mstar_xpu_i2t.yaml}"
else
  source scripts/env_cuda.sh; SERVE=scripts/serve_mstar_cuda.sh; CONFIG="${CONFIG:-configs/bagel_mstar_i2t.yaml}"
fi
SESSIONS="${SESSIONS:-8}"
WAIT_HOURS="${WAIT_HOURS:-2}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1000}"
PY="$ROOT/envs/mstar/bin/python"
BASE="results/smoke/$MM_MACHINE/mstar/image-end-pool"
source scripts/_queue_common.sh
mkdir -p "$BASE"

start_with_retry probe-imgend 1 "$BASE" -- "$SERVE" --name probe-imgend --model bagel \
  --config "$CONFIG" --port 18611 --encoder-cache-mb 0 || exit 1
# 980 先跑（池子空），再跑 512
for res in 980 512; do
  "$PY" -m bench.upload --server-dir "$BASE/server" --arm Q --sessions "$SESSIONS" --questions 3 \
    --res $res --warmup-text "Look at this image." --session-tag "probe-$res-$RANDOM" --out "$BASE/records.jsonl" || break
done
stop_started probe-imgend
"$PY" - "$BASE/records.jsonl" <<'EOF'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    if "rows" in r:
        print(r["res"], [(row.get("observation") or {}).get("prefix_hit_tokens") for row in r["rows"]])
EOF
