"""G6 第六轮（2026-12-22）：results/g6-fuse 各变体的单路首 token 中位数与答对数 → summary.json。
每个会话去掉第 1 次回答（指令第一次 prefill）。
用法：python bench/fuse_summary.py results/g6-fuse/5880
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

base = Path(sys.argv[1])
out = {}
for d in sorted(p for p in base.iterdir() if (p / "records.jsonl").exists()):
    t, ok, n = defaultdict(list), defaultdict(int), defaultdict(int)
    for line in open(d / "records.jsonl"):
        r = json.loads(line)
        if "_meta" in r:
            continue
        key = f"{r.get('arm') or r.get('mode')}:{r.get('instr')}"
        for q in r["requests"]:
            if q["index"] <= 1:
                continue
            n[key] += 1
            ok[key] += bool(q.get("correct"))
            if q.get("ttft_ms") is not None:
                t[key].append(q["ttft_ms"])
    out[d.name] = {k: {"ttft_med": round(st.median(v), 1), "p90": round(sorted(v)[int(0.9 * (len(v) - 1))], 1),
                       "n": len(v), "correct": ok[k], "total": n[k]} for k, v in t.items()}
json.dump(out, open(base / "summary.json", "w"), ensure_ascii=False, indent=1)
keys = sorted({k for v in out.values() for k in v})
print("变体".ljust(14) + "".join(k.rjust(16) for k in keys))
for name, v in out.items():
    print(name.ljust(14) + "".join((f"{v[k]['ttft_med']} ({v[k]['correct']}/{v[k]['total']})" if k in v else "-").rjust(16) for k in keys))
