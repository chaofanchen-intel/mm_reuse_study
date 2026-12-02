"""G5 汇总：每个变体 × 指令长度 × 指令位置（含预热 +W），TTFT 中位数（ms）分三类：第一个请求、换指令的那个请求、
其余（稳态，另分换前 / 换后；滑动窗口只算窗口已满的请求）。--json 另存图表用的数据（含稳态 TTFT 随帧数的中位数）。
M* 的服务目录有 c1.log 时（--c1 目录...），按请求数 Thinker prefill 步（publish 行）。

python -m bench.monitor_summary results/g5-long/5880/*/records.jsonl --ws results/g5-long/5880/vllm-omni/ws.jsonl \
    [--json results/g5-long/5880/summary.json] [--c1 results/g5-long/5880/mstar-*/server]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
from collections import Counter, defaultdict

ORDER_INSTR = {"short": 0, "long": 1, "xlong": 2}


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 1) if xs else None


def fmt(x):
    return "–" if x is None else f"{x:.0f}"


def fmt_pct(x):
    return "–" if x is None else f"{x:.0%}"


def rng(xs):
    xs = [x for x in xs if x is not None]
    return f"{min(xs):.0f}–{max(xs):.0f}" if xs else "–"


def kind_of(index, first_of_text):
    return "first" if index == 0 else "change" if first_of_text else "steady"


def thinker_steps(server_dir: str) -> dict:
    """c1.log 里每个请求的 Thinker prefill 步数（publish 行；预热请求与提问一起算）→ {步数: 请求数}。"""
    path = os.path.join(server_dir, "c1.log")
    if not os.path.exists(path):
        return {}
    per = Counter()
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) > 2 and f[2] == "publish":
            per[f[1]] += 1
    return dict(sorted(Counter(per.values()).items()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("records", nargs="+")
    p.add_argument("--ws", default=None)
    p.add_argument("--change", type=float, default=14.0)
    p.add_argument("--json", default=None)
    p.add_argument("--c1", nargs="*", default=[])
    a = p.parse_args()
    rows = defaultdict(lambda: defaultdict(list))
    for path in a.records:
        for line in open(path):
            rec = json.loads(line)
            if "_meta" in rec:
                continue
            var = rec.get("variant") or rec["framework"]
            if rec.get("load", "grow") != "grow":
                var += f" {rec['load']}{rec['window']}"
            k = (var, rec.get("instr", "short"), rec["text_pos"])
            if rec.get("busy_s") is not None:
                rows[k]["busy"].append(rec["busy_s"] / rec["span_s"])
            for r in rec["requests"]:
                kind = kind_of(r["index"], r["first_of_text"])
                if kind == "steady" and rec.get("load") == "window" and r["n_frames"] < rec["window"]:
                    kind = "fill"   # 滑动窗口未满（前几秒）：不算稳态
                rows[k][kind].append(r["ttft_ms"])
                rows[k]["n"].append(1)
                rows[k]["ok"].append(int(r["correct"]))
                rows[k]["late"].append(int(r["late"]))
                rows[k]["retry"].append(int(bool(r.get("c4_retry"))))
                rows[k]["err"].append(int(bool(r.get("error"))))
                if kind == "steady":
                    rows[k]["steady_" + ("pre" if r["tick"] < a.change else "post")].append(r["ttft_ms"])
                    rows[k]["by_frames"].append((r["n_frames"], r["ttft_ms"]))
    if a.ws:
        for line in open(a.ws):
            rec = json.loads(line)
            if "_meta" in rec:
                continue
            k = ("vLLM-Omni WS", rec.get("instr") or "short", "tail+W")
            for q in rec.get("queries", []):
                t = q["t_query"]
                kind = "first" if q["query_index"] == 0 else "change" if a.change <= t < a.change + 1.0 else "steady"
                v = q.get("ms_first_text")
                rows[k][kind].append(v)
                rows[k]["n"].append(1)
                rows[k]["ok"].append(int(q.get("correct", False)))
                rows[k]["err"].append(int(bool(q.get("error"))))
                if kind == "steady":
                    rows[k]["steady_" + ("pre" if t < a.change else "post")].append(v)
                    rows[k]["by_frames"].append((q.get("frames_sent"), v))

    def order(item):
        (var, instr, pos), _ = item
        return (ORDER_INSTR.get(instr, 9), "+W" in pos, var, pos)

    print("| 变体 | 指令长度 | 位置 | 第一个请求 | 换指令的请求 | 稳态（换前 / 换后） | 稳态范围 | 正确 | 晚发 | C4 重发 | 错误 | 服务忙 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    out = []
    for (var, instr, pos), d in sorted(rows.items(), key=order):
        r = {"variant": var, "instr": instr, "pos": pos, "first": med(d["first"]), "change": med(d["change"]),
             "steady": med(d["steady"]), "steady_pre": med(d["steady_pre"]), "steady_post": med(d["steady_post"]),
             "ok": sum(d["ok"]), "n": len(d["n"]), "late": sum(d["late"]), "retry": sum(d["retry"]),
             "err": sum(d["err"]), "busy": round(st.mean(d["busy"]), 3) if d["busy"] else None}
        byf = defaultdict(list)
        for n, v in d["by_frames"]:
            if n is not None and v is not None:
                byf[n].append(v)
        r["steady_by_frames"] = {n: med(v) for n, v in sorted(byf.items())}
        out.append(r)
        print(f"| {var} | {instr} | {pos} | {fmt(r['first'])} | {fmt(r['change'])} | {fmt(r['steady'])}"
              f"（{fmt(r['steady_pre'])} / {fmt(r['steady_post'])}） | {rng(d['steady'])} | {r['ok']}/{r['n']} | "
              f"{r['late']} | {r['retry']} | {r['err']} | {fmt_pct(r['busy'])} |")
    steps = {os.path.basename(os.path.dirname(os.path.abspath(sd))): thinker_steps(sd) for sd in a.c1}
    if steps:
        print("\nThinker prefill 步数 / 请求（c1.log，含预热请求）：")
        for name, c in steps.items():
            print(f"- {name}: " + "，".join(f"{k} 步 {v} 个" for k, v in c.items()))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"rows": out, "thinker_steps": steps}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
