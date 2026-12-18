"""G6 v2 画像（2026-12-16）：按会话把 M* request_stats.log 切开，输出回答（vidturn）与预热（vidwarm）的时间线与各节点 walk 中位数。
会话顺序与 scripts/run_g6_v2_breakdown_cuda.sh 的 ms 段相同：short / xlong 各 2 轮，每轮先不预热、后预热；每会话 20 次回答。
用法：python scripts/probes/g6_breakdown_mstar.py results/g6-v2-breakdown/5880/mstar-v2/server/request_stats.log --json out.json
"""
import json
import statistics as st
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mstar_request_stats import parse  # noqa: E402

NAMES = ["short", "short+W", "short", "short+W", "xlong", "xlong+W", "xlong", "xlong+W"]
KEYS = ["recv → preprocess done", "preprocess done → conductor ingest", "conductor ingest → first chunk",
        "first chunk → last chunk", "total", "worker span (same-host clocks)"]


def med(vals):
    vals = [v for v in vals if v is not None]
    return round(st.median(vals), 1) if vals else None


def main():
    reqs = parse(sys.argv[1])
    sess, cur, turns = [], [], 0
    for r in reqs:
        cur.append(r)
        if r["rid"].startswith("vidturn"):
            turns += 1
            if turns == 20:
                sess.append(cur); cur, turns = [], 0
    agg = {}
    for n, s in zip(NAMES, sess):
        a = agg.setdefault(n, {"turn": [], "warm": []})
        a["turn"] += [r for r in s if r["rid"].startswith("vidturn")][1:]   # 去掉每会话第一次（冷）
        a["warm"] += [r for r in s if r["rid"].startswith("vidwarm")]
    out = {}
    for n, a in agg.items():
        o = {}
        for kind in ("turn", "warm"):
            rs = a[kind]
            if len(rs) < 5:
                continue
            walks = sorted({w for r in rs for w in r["walks"]})
            o[kind] = {"n": len(rs),
                       "timeline": {k: med(r["timeline"].get(k) for r in rs) for k in KEYS},
                       "walks_all_ms": {w: med(r["walks"].get(w, {}).get("all") for r in rs) for w in walks},
                       "walks_fwd_ms": {w: med(r["walks"].get(w, {}).get("fwd") for r in rs) for w in walks}}
        out[n] = o
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
