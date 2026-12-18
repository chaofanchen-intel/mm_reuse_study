"""把 nsys 采集（sqlite）按客户端记录的每次回答切开：从发出提问到首 token，每个进程（每张卡的 worker）
GPU 在什么时刻算了什么、空了多久。

对齐：records 里每次回答有 t_abs（客户端 time.time()，发出提问时刻）和 ttft_ms；nsys 的时间戳加上
TARGET_INFO_SESSION_START_TIME.utcEpochNs 换成墙钟。同一台机器，时钟相同。

输出（--json）：每次回答、每个进程的段列表 [起点 ms（相对发出提问）、终点、核函数忙时、核数、前几名核函数]，
以及汇总（中位数）：窗口内各进程忙时、第一个核函数的起点、最后一个核函数的终点、最大空隙。

python scripts/probes/nsys_turns.py prof-warm.sqlite records-warm.jsonl [--gap 0.3] [--json out.json] [--show 2]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics as st
from collections import Counter, defaultdict


def load(db: str):
    con = sqlite3.connect(db)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    t0 = con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    procs = {}
    try:
        for gpid, pid, name in con.execute("SELECT globalPid, pid, name FROM PROCESSES"):
            procs[gpid] = f"{pid}:{name}"
    except sqlite3.Error:
        pass
    kern = defaultdict(list)
    for s, e, n, gpid, dev in con.execute(
        "SELECT start, end, shortName, globalPid, deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ):
        kern[(gpid, dev)].append((s + t0, e + t0, names.get(n, str(n))))
    mem = defaultdict(list)
    try:
        for s, e, gpid, dev, kind, size in con.execute(
            "SELECT start, end, globalPid, deviceId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"
        ):
            mem[(gpid, dev)].append((s + t0, e + t0, kind, size))
    except sqlite3.Error:
        pass
    nvtx = []
    try:
        for s, e, txt, tid in con.execute(
            "SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)), globalTid FROM NVTX_EVENTS "
            "WHERE end IS NOT NULL ORDER BY start"
        ):
            nvtx.append((s + t0, e + t0, txt or "", tid))
    except sqlite3.Error:
        pass
    return kern, mem, nvtx, procs


def segments(ks, gap_ns):
    out, cur = [], []
    last = None
    for k in ks:
        if last is not None and k[0] - last > gap_ns:
            out.append(cur)
            cur = []
        cur.append(k)
        last = k[1] if last is None else max(last, k[1])
    if cur:
        out.append(cur)
    return out


def busy(ks) -> float:
    tot, cs, ce = 0, None, None
    for s, e, *_ in ks:
        if ce is None or s > ce:
            if ce is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if ce is not None:
        tot += ce - cs
    return tot


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("records")
    p.add_argument("--gap", type=float, default=0.3, help="ms：相邻核函数间隔超过它就分段")
    p.add_argument("--pre", type=float, default=0.0, help="ms：窗口向前多看多少（看提问前的预热）")
    p.add_argument("--json")
    p.add_argument("--show", type=int, default=2, help="打印前几次回答的段明细")
    a = p.parse_args()
    kern, mem, nvtx, procs = load(a.db)
    turns = []
    for line in open(a.records):
        r = json.loads(line)
        if "_meta" in r:
            continue
        for q in r["requests"]:
            if q.get("t_abs") and q.get("ttft_ms") and q["index"] > 0:
                turns.append((q["t_abs"] * 1e9, q["ttft_ms"], q["index"]))
    gap = a.gap * 1e6
    per = []
    for k, (t, ttft, idx) in enumerate(turns):
        lo, hi = t - a.pre * 1e6, t + ttft * 1e6
        row = {"index": idx, "ttft_ms": ttft, "procs": {}}
        for key, ks in kern.items():
            w = [x for x in ks if x[1] > lo and x[0] < hi]
            if not w:
                continue
            segs = []
            for sg in segments(w, gap):
                c = Counter()
                for s, e, n in sg:
                    c[n] += e - s
                segs.append({"start_ms": round((sg[0][0] - t) / 1e6, 2), "end_ms": round((max(x[1] for x in sg) - t) / 1e6, 2),
                             "busy_ms": round(busy(sg) / 1e6, 2), "n": len(sg),
                             "top": [(n[:60], round(v / 1e6, 2)) for n, v in c.most_common(3)]})
            m = [x for x in mem.get(key, []) if x[1] > lo and x[0] < hi]
            row["procs"][f"{procs.get(key[0], key[0])}/dev{key[1]}"] = {
                "busy_ms": round(busy(w) / 1e6, 2), "first_ms": segs[0]["start_ms"], "last_ms": segs[-1]["end_ms"],
                "n_kernels": len(w), "memcpy_ms": round(sum(e - s for s, e, *_ in m) / 1e6, 2), "segments": segs}
        per.append(row)
        if k < a.show:
            print(f"--- 回答 #{idx} 首 token {ttft} ms")
            for pk, pv in row["procs"].items():
                print(f"  {pk}: 忙 {pv['busy_ms']} ms，{pv['n_kernels']} 个核，{pv['first_ms']} → {pv['last_ms']} ms，拷贝 {pv['memcpy_ms']} ms")
                for sg in pv["segments"]:
                    if sg["busy_ms"] >= 0.2:
                        print(f"     {sg['start_ms']:7.2f} → {sg['end_ms']:7.2f}  忙 {sg['busy_ms']:6.2f}  核 {sg['n']:4d}  {sg['top'][:2]}")
    summ = defaultdict(lambda: defaultdict(list))
    for row in per:
        for pk, pv in row["procs"].items():
            for f in ("busy_ms", "first_ms", "last_ms", "n_kernels", "memcpy_ms"):
                summ[pk][f].append(pv[f])
    out = {"turns": len(per), "ttft_ms": st.median([r["ttft_ms"] for r in per]) if per else None,
           "procs": {pk: {f: round(st.median(v), 2) for f, v in d.items()} | {"n_turns": len(d["busy_ms"])} for pk, d in summ.items()}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.json:
        json.dump({"summary": out, "turns": per}, open(a.json, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
