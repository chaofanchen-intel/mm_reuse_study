"""把一次 nsys 采集里某张卡上的 GPU 活动切成“段”（相邻核函数间隔 > --gap ms 即分段），每段给出：
墙钟跨度、核函数忙时（区间并集）、空闲占比、核函数个数、最耗时的几类核函数；可按名字关键词把段归类。

用来回答：一个 prefill 步里 GPU 有多少时间在算、多少时间在等主机发射（launch-bound）。

python scripts/probes/nsys_steps.py prof.sqlite --device 0 [--gap 1.5] [--min-ms 5] [--json out.json]
（先 nsys export --type sqlite -o prof.sqlite prof.nsys-rep）
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter


def load(db: str, device: int):
    con = sqlite3.connect(db)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    rows = con.execute(
        "SELECT start, end, shortName, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId = ? ORDER BY start",
        (device,),
    ).fetchall()
    nccl = []
    return [(s, e, names.get(n, str(n)), st) for s, e, n, st in rows], nccl


def segments(kernels, gap_ns: float):
    seg, out = [], []
    last_end = None
    for k in kernels:
        if last_end is not None and k[0] - last_end > gap_ns:
            out.append(seg)
            seg = []
        seg.append(k)
        last_end = k[1] if last_end is None else max(last_end, k[1])
    if seg:
        out.append(seg)
    return out


def busy(seg) -> float:
    tot, cur_s, cur_e = 0, None, None
    for s, e, *_ in seg:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--gap", type=float, default=1.5, help="ms")
    p.add_argument("--min-ms", type=float, default=3.0, help="只列墙钟跨度不短于此的段")
    p.add_argument("--top", type=int, default=6)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    kernels, _ = load(a.db, a.device)
    out = []
    t0 = kernels[0][0] if kernels else 0
    for seg in segments(kernels, a.gap * 1e6):
        wall = (max(e for _, e, *_ in seg) - seg[0][0]) / 1e6
        if wall < a.min_ms:
            continue
        b = busy(seg) / 1e6
        by = Counter()
        for s, e, n, _ in seg:
            by[n] += (e - s) / 1e6
        out.append({"t_ms": round((seg[0][0] - t0) / 1e6, 1), "wall_ms": round(wall, 2), "busy_ms": round(b, 2),
                    "idle_frac": round(1 - b / wall, 3) if wall else 0, "kernels": len(seg),
                    "top": [(n, round(v, 2)) for n, v in by.most_common(a.top)]})
    for r in out:
        print(f"t={r['t_ms']:9.1f}  wall {r['wall_ms']:7.2f}  busy {r['busy_ms']:7.2f}  idle {r['idle_frac']:.0%}  "
              f"k={r['kernels']:5d}  " + ", ".join(f"{n[:28]}:{v}" for n, v in r["top"][:4]))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
