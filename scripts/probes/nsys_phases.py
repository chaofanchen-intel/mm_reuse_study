"""nsys_turns.py 的 --json 结果 → 每次回答的四段（中位数）：
  front = 提问 → 视觉编码第一个核函数；enc = 编码段；gap = 编码段结束 → Thinker 段开始；thk = Thinker 段开始 → 首 token。
认段：编码段 = 前几名核函数里没有 fused_moe、忙时 ≥ 3 ms 的第一段；Thinker 段 = 编码段之后第一个前几名里有 fused_moe、忙时 ≥ 10 ms 的段
（多张卡取最早开始的那张）。另给编码段、Thinker 段的 GPU 忙时，以及 Thinker 段里 allreduce 与 MoE 的时间。

python scripts/probes/nsys_phases.py turns-warm.json [...] --out phases.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st


def phases(turn):
    enc, thk = None, None
    for proc in turn["procs"].values():
        for sg in proc["segments"]:
            names = " ".join(n for n, _ in sg["top"])
            if "fused_moe" not in names and sg["busy_ms"] >= 3 and (enc is None or sg["start_ms"] < enc["start_ms"]):
                enc = sg
    if enc is None:
        return None
    for proc in turn["procs"].values():
        for sg in proc["segments"]:
            names = " ".join(n for n, _ in sg["top"])
            if "fused_moe" in names and sg["busy_ms"] >= 10 and sg["start_ms"] >= enc["end_ms"] - 0.5:
                if thk is None or sg["start_ms"] < thk["start_ms"]:
                    thk = sg
    if thk is None:
        return None
    top = dict(thk["top"])
    ar = sum(v for n, v in top.items() if "reduce" in n.lower() or "nccl" in n.lower() or "ipc_tp" in n.lower())
    return {"front": enc["start_ms"], "enc": enc["end_ms"] - enc["start_ms"], "enc_busy": enc["busy_ms"],
            "gap": thk["start_ms"] - enc["end_ms"], "thk": turn["ttft_ms"] - thk["start_ms"], "thk_busy": thk["busy_ms"],
            "thk_moe": top.get("fused_moe_kernel", 0.0), "thk_allreduce": ar, "ttft": turn["ttft_ms"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("turns", nargs="+")
    p.add_argument("--out")
    a = p.parse_args()
    out = {}
    for path in a.turns:
        rows = [x for x in (phases(t) for t in json.load(open(path))["turns"]) if x]
        med = {k: round(st.median(r[k] for r in rows), 1) for k in rows[0]} if rows else {}
        med["n"] = len(rows)
        out[path] = med
        print(path, json.dumps(med, ensure_ascii=False))
    if a.out:
        json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
