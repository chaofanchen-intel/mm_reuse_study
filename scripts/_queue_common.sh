# 实验脚本共用：等待空闲卡、带重试地启动服务、退出时停止本脚本启动的服务。由 run_*.sh source。
# 需要调用方先设置：WAIT_HOURS、GPU_BUSY_MIB；可用数组 STARTED 记录已启动的服务名。
# 只在 ALLOWED_GPUS（逗号分隔，空 = 不限）中挑卡。
STARTED=()
log() { echo "[$(date +%H:%M:%S)] $*"; }
cleanup() { for n in "${STARTED[@]}"; do [[ -n "$n" ]] && scripts/stop_serve.sh "$n" >/dev/null 2>&1 && log "已停止 $n"; done; }
trap cleanup EXIT

free_gpus() {  # 打印空闲卡（逗号分隔）；MM_PLATFORM=xpu 时用 xpu-smi
  if [[ "${MM_PLATFORM:-cuda}" == xpu ]]; then
    local i used out=()
    for i in $(timeout -s KILL 20 xpu-smi discovery 2>/dev/null | awk -F'|' '/Device Name/ {gsub(/ /,"",$2); print $2}'); do
      used="$(timeout -s KILL 20 xpu-smi stats -d "$i" 2>/dev/null | awk -F'|' '/GPU Memory Used/ {gsub(/ /,"",$3); print $3}')"
      [[ -n "$used" ]] && (( used < GPU_BUSY_MIB )) && out+=("$i")
    done
    (IFS=,; echo "${out[*]}")
    return 0
  fi
  local rows
  rows="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null)" ||
    rows="$(timeout -s KILL 120 envs/mstar/bin/python scripts/probes/cuda_used_mib.py 2>/dev/null)"   # NVML 坏了时
  # 后备查询自己占约 350 MiB，低于 GPU_BUSY_MIB，不影响判断
  awk -F', *' -v t="$GPU_BUSY_MIB" '$2 < t {print $1}' <<< "$rows" | paste -sd, -
}

allowed() {  # allowed LIST → LIST 与 ALLOWED_GPUS 的交集（ALLOWED_GPUS 为空时原样输出）
  [[ -z "${ALLOWED_GPUS:-}" ]] && { echo "$1"; return; }
  comm -12 <(tr ',' '\n' <<< "$1" | sort) <(tr ',' '\n' <<< "$ALLOWED_GPUS" | sort) | sort -n | paste -sd, -
}

wait_gpus() {  # wait_gpus N → 打印 N 张"连续 3 次检查（间隔 30 s）都空闲"的卡
  local n="$1" deadline=$(( $(date +%s) + WAIT_HOURS * 3600 )) f k
  while true; do
    f="$(allowed "$(free_gpus)")"; k=0
    while (( k < 2 )) && [[ -n "$f" ]]; do
      sleep 30
      f="$(comm -12 <(tr ',' '\n' <<< "$f" | sort) <(allowed "$(free_gpus)" | tr ',' '\n' | sort) | paste -sd, -)"
      k=$(( k + 1 ))
    done
    if [[ -n "$f" ]] && (( $(tr ',' '\n' <<< "$f" | wc -l) >= n )); then
      tr ',' '\n' <<< "$f" | sort -n | head -n "$n" | paste -sd, -; return 0
    fi
    (( $(date +%s) > deadline )) && { log "等待 $n 张空闲卡超时（${WAIT_HOURS} h）" >&2; return 1; }
    sleep 30
  done
}

start_with_retry() {  # start_with_retry NAME N_GPUS OUTDIR -- SERVE_ARGS...（--gpus/--out/--wait 由本函数填）
  local name="$1" n="$2" dir="$3"; shift 4
  local attempt g
  for attempt in 1 2 3; do
    log "$name：等待 $n 张稳定空闲的卡（第 $attempt 次）"
    g="$(wait_gpus "$n")" || return 1
    log "$name：GPU $g"
    if "$@" --gpus "$g" --out "$dir/server" --wait; then
      STARTED+=("$name"); return 0
    fi
    scripts/stop_serve.sh "$name" >/dev/null 2>&1
    mv "$dir/server" "$dir/server-failed-$(date +%H%M%S)"
    log "$name：启动失败（多半是别人的任务同时占了卡），重试"
  done
  return 1
}

stop_started() {  # stop_started NAME：停止并从 STARTED 中移除
  scripts/stop_serve.sh "$1"; STARTED=("${STARTED[@]/$1}")
}
