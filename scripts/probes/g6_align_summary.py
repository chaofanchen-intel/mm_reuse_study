"""分页对齐验证（2026-12-23）：三组只差 prefill_vision 档位的运行 → 每种指令的首 token 与 Thinker 前向中位数。
回答请求 id 是 vidturn-*，只跑 vws+W 时按指令 short/long/xlong × 3 个会话、每 20 个一段；每段去掉第一次。
用法：python scripts/probes/g6_align_summary.py results/g6-align/5880"""
import collections
import json
import statistics as st
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mstar_request_stats import parse  # noqa: E402

base = sys.argv[1]
out = {}
for tag in ("base", "b416", "no320"):
    reqs = [r for r in parse(f"{base}/{tag}/server/request_stats.log") if r["rid"].startswith("vidturn")]
    ttft = collections.defaultdict(list)
    wrong = 0
    with open(f"{base}/{tag}/records.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if "requests" in r:
                ttft[r["instr"]] += [q["ttft_ms"] for q in r["requests"][1:]]
                wrong += sum(not q["correct"] for q in r["requests"][1:])
    assert len(reqs) == 180, (tag, len(reqs))
    out[tag] = {"wrong": wrong}
    for i, instr in enumerate(("short", "long", "xlong")):
        seg = [r for s in range(3) for r in reqs[i * 60 + s * 20 + 1:i * 60 + (s + 1) * 20]]
        out[tag][instr] = {"n": len(ttft[instr]), "ttft_ms": round(st.median(ttft[instr]), 1),
                           "fwd_ms": round(st.median(r["walks"]["Thinker/prefill_vision"]["fwd"] for r in seg), 1)}
with open(f"{base}/summary.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
