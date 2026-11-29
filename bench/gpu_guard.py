"""检查服务所在 GPU 上是否有别的进程（DESIGN 10.2）。5880 是多人共用的机器，别人的任务可能在测量中途占用同一张卡。

foreign_procs(manifest) → [{"gpu": 索引, "pid": ..., "mib": ...}]：在服务的 GPU 上、但不属于服务进程组的计算进程。
服务以 setsid 启动，manifest["pid"] 就是进程组 ID。查询失败时返回 None（记录里写 None，不当作"没有"）。

XPU（manifest["platform"] == "xpu"，B70）：`xpu-smi ps` 只列出本用户可见的进程（别的用户或容器的进程不出现），
所以改按显存核对：卡上已用显存减去服务进程组各进程分配的显存，差值超过 FOREIGN_MIB 记为一条 pid 为 None 的条目。
"""
from __future__ import annotations

import json
import os
import re
import subprocess

FOREIGN_MIB = 1024


def _query(args: list[str]) -> list[list[str]]:
    out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         timeout=10, check=True).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def _xpu(args: list[str]) -> str:
    return subprocess.run(["xpu-smi", *args], capture_output=True, text=True, timeout=20, check=True).stdout


def _foreign_xpu(gpus: set[str], pgid: int) -> list[dict]:
    found = []
    for g in sorted(gpus, key=int):
        m = re.search(r"GPU Memory Used \(MiB\)\s*\|\s*(\d+)", _xpu(["stats", "-d", g]))
        if not m:
            raise RuntimeError(f"xpu-smi stats -d {g}: no memory line")
        used = float(m.group(1))
        own = 0.0
        for p in json.loads(_xpu(["ps", "-d", g, "-j"]) or "{}").get("device_util_by_proc_list", []):
            try:
                if os.getpgid(int(p["process_id"])) == int(pgid):
                    own += p.get("mem_size", 0) / 1024   # kB → MiB
            except ProcessLookupError:
                continue
        if used - own > FOREIGN_MIB:
            found.append({"gpu": g, "pid": None, "mib": round(used - own, 1), "used_mib": used, "own_mib": round(own, 1)})
    return found


def foreign_procs(manifest: dict) -> list[dict] | None:
    gpus = {g.strip() for g in str(manifest.get("gpus", "")).split(",") if g.strip()}
    pgid = manifest.get("pid")
    if not gpus or pgid is None:
        return None
    if manifest.get("platform") == "xpu":
        try:
            return _foreign_xpu(gpus, int(pgid))
        except Exception:
            return None
    try:
        bus = {b: idx for idx, b in _query(["--query-gpu=index,pci.bus_id"])}
        apps = _query(["--query-compute-apps=pid,gpu_bus_id,used_memory"])
    except Exception:
        return None
    found = []
    for pid, b, mib in apps:
        idx = bus.get(b)
        if idx not in gpus:
            continue
        try:
            if os.getpgid(int(pid)) == int(pgid):
                continue
        except ProcessLookupError:
            continue
        found.append({"gpu": idx, "pid": int(pid), "mib": float(mib) if mib.replace(".", "", 1).isdigit() else None})
    return found
