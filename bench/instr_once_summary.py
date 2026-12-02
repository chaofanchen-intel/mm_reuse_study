"""G6 汇总：变体 × 做法（mode）× 指令长度：稳态首 token 中位数（不计第一个请求）、范围、正确率、每请求前缀命中 token，
以及会话是否中途失败（服务崩溃）。

python -m bench.instr_once_summary results/g6-instr-once/5880/*/records.jsonl [--json summary.json]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict

ORDER = {"short": 0, "long": 1, "xlong": 2}
MODE_LAB = {"chat-sys": "聊天接口，指令每次重发（在前）", "chat-tail": "聊天接口，指令每次重发（在后）",
            "rt": "/v1/realtime（指令只发一次）", "vws": "/v1/video/chat/stream（指令只发一次，服务端预热）",
            "msess": "C7 /v1/video/stream（指令只发一次）", "msess+W": "C7 /v1/video/stream + 预热"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("records", nargs="+")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    g = defaultdict(lambda: defaultdict(list))
    for path in a.records:
        for line in open(path):
            r = json.loads(line)
            if "_meta" in r:
                continue
            k = (r["variant"], r["mode"], r["instr"])
            reqs = r["requests"]
            ok = [q for q in reqs if not q.get("error") and q.get("ttft_ms") is not None]
            g[k]["ttft"] += [q["ttft_ms"] for q in ok if q["index"] > 0]
            g[k]["first"] += [q["ttft_ms"] for q in ok if q["index"] == 0]
            g[k]["correct"] += [int(q["correct"]) for q in ok]
            g[k]["err"] += [int(bool(q.get("error"))) for q in reqs]
            g[k]["sessions"].append(1)
            g[k]["failed"].append(int(any(q.get("error") for q in reqs)))
            if r.get("prefix_hit_tokens") is not None and reqs:
                g[k]["hit_per_req"].append(r["prefix_hit_tokens"] / len(reqs))
    rows = []
    print("| 变体 | 做法 | 指令 | 稳态首 token 中位数（ms） | 范围 | 第一个 | 正确 | 每请求前缀命中 token | 会话（失败） |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in sorted(g, key=lambda k: (k[0], k[1], ORDER.get(k[2], 9))):
        d = g[k]
        med = round(st.median(d["ttft"]), 1) if d["ttft"] else None
        row = {"variant": k[0], "mode": k[1], "instr": k[2], "steady": med,
               "lo": min(d["ttft"]) if d["ttft"] else None, "hi": max(d["ttft"]) if d["ttft"] else None,
               "first": round(st.median(d["first"]), 1) if d["first"] else None,
               "ok": sum(d["correct"]), "n": len(d["correct"]),
               "hit_per_req": round(st.median(d["hit_per_req"])) if d["hit_per_req"] else None,
               "sessions": len(d["sessions"]), "failed": sum(d["failed"])}
        rows.append(row)
        f = lambda x: "–" if x is None else f"{x:.0f}"
        print(f"| {k[0]} | {MODE_LAB.get(k[1], k[1])} | {k[2]} | {f(med)} | {f(row['lo'])}–{f(row['hi'])} | "
              f"{f(row['first'])} | {row['ok']}/{row['n']} | {f(row['hit_per_req'])} | {row['sessions']}（{row['failed']}） |")
    if a.json:
        json.dump({"rows": rows}, open(a.json, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
