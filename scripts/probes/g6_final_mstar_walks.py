"""第三轮（2026-12-17）：M* 最终版 --log-stats 的 request_stats.log → 每次回答的时间线与各 walk 耗时（中位数）。
run_g6_final_cuda.sh 的顺序：指令 short/long/xlong × 会话 × 接口（vws, vws+W, rt, rt+W, chat）；
回答的请求 id：视频流 vidturn-*，realtime rtturn-*，每 20 个一段，段内交替“不预热 / 预热”。每段去掉第一次。
用法：python scripts/probes/g6_final_mstar_walks.py <request_stats.log> --json out.json
"""
import json
import statistics as st
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mstar_request_stats import parse  # noqa: E402

INSTR = ["short", "long", "xlong"]


def med(v):
    v = [x for x in v if x is not None]
    return round(st.median(v), 1) if v else None


def main():
    reqs = parse(sys.argv[1])
    out = {}
    for kind, lab in (("vidturn", "vws"), ("rtturn", "rt")):
        rs = [r for r in reqs if r["rid"].startswith(kind)]
        blocks = [rs[i:i + 20] for i in range(0, len(rs), 20)]
        nper = len(blocks) // 3   # 每种指令的段数
        for bi, b in enumerate(blocks):
            instr = INSTR[min(bi // nper, 2)]
            key = f"{lab}{'+W' if bi % 2 else ''}:{instr}"
            d = out.setdefault(key, {"tl": {}, "walk_all": {}, "walk_fwd": {}, "walk_n": {}})
            for r in b[1:]:
                for a, v in r["timeline"].items():
                    d["tl"].setdefault(a, []).append(v)
                for a, w in r["walks"].items():
                    d["walk_all"].setdefault(a, []).append(w["all"])
                    d["walk_fwd"].setdefault(a, []).append(w["fwd"])
                    d["walk_n"].setdefault(a, []).append(w["n"])
    res = {}
    for k, d in out.items():
        res[k] = {"n": len(next(iter(d["tl"].values()), [])),
                  "timeline_ms": {a: med(v) for a, v in d["tl"].items()},
                  "walk_all_ms": {a: med(v) for a, v in d["walk_all"].items()},
                  "walk_fwd_ms": {a: med(v) for a, v in d["walk_fwd"].items()},
                  "walk_n": {a: med(v) for a, v in d["walk_n"].items()}}
    print(json.dumps({k: v for k, v in res.items() if k.endswith("xlong")}, ensure_ascii=False, indent=1))
    if "--json" in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index("--json") + 1], "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
