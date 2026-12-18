"""解析 M* --log-stats 的 request_stats.log：每个请求的时间线与各 walk 的 CPU 计时，按回答（vidturn）/ 预热（vidwarm）分组取中位数。
用法：python scripts/probes/mstar_request_stats.py <request_stats.log> [--json out.json]
"""
import json
import re
import statistics as st
import sys
from collections import defaultdict


def parse(path):
    reqs, cur, section = [], None, None
    for line in open(path):
        m = re.match(r"\s*Request profile: (\S+)", line)
        if m:
            cur = {"rid": m.group(1), "timeline": {}, "walks": {}, "images": 0}
            reqs.append(cur)
            section = None
            continue
        if cur is None:
            continue
        s = line.rstrip("\n")
        if s.strip().startswith("Timeline:"):
            section = "tl"; continue
        if s.strip().startswith("Graph timings"):
            section = "gt"; continue
        if s.strip().startswith("Tensor transfer") or s.strip().startswith("*"):
            section = None; continue
        mi = re.match(r"\s*image\s+x(\d+)", s)
        if mi:
            cur["images"] = int(mi.group(1))
        if section == "tl":
            mt = re.match(r"\s+(.+?)\s{2,}([0-9.]+) ms", s)
            if mt:
                cur["timeline"][mt.group(1).strip()] = float(mt.group(2))
        elif section == "gt":
            mn = re.match(r"   (\w+)\s*$", s)
            if mn:
                cur["_node"] = mn.group(1)
                continue
            mg = re.match(r"\s+(\w+)\s+n=(\d+)\s+([0-9.]+)\s+\(\s*([0-9.]+)\)\s+([0-9.]+)", s)
            if mg:
                cur["walks"][cur.get("_node", "?") + "/" + mg.group(1)] = {"n": int(mg.group(2)), "all": float(mg.group(3)), "fwd": float(mg.group(5))}
    return reqs


def summarize(reqs, skip_first=2):
    groups = defaultdict(list)
    for r in reqs:
        kind = r["rid"].split("-")[0]
        groups[(kind, r["images"])].append(r)
    out = {}
    for k, rs in sorted(groups.items()):
        rs = rs[skip_first:] if len(rs) > skip_first + 3 else rs
        tl = defaultdict(list); wk = defaultdict(list); wn = defaultdict(list)
        for r in rs:
            for a, b in r["timeline"].items():
                tl[a].append(b)
            for a, b in r["walks"].items():
                wk[a].append(b["all"]); wn[a].append(b["n"])
        out[f"{k[0]} images={k[1]}"] = {
            "n": len(rs),
            "timeline_ms": {a: round(st.median(b), 1) for a, b in tl.items()},
            "walk_ms": {a: round(st.median(b), 1) for a, b in wk.items()},
            "walk_present": {a: f"{len(b)}/{len(rs)}" for a, b in wk.items()},
        }
    return out


if __name__ == "__main__":
    res = summarize(parse(sys.argv[1]))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if "--json" in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index("--json") + 1], "w"), ensure_ascii=False, indent=1)
