"""G6 v2 画像（2026-12-16）：解析 vLLM-Omni --shim time 的 shim.log，按请求类型输出每次回答的
前缀命中、新算 token、编码器调用数与耗时、prefill 步的 GPU 时间（execute_model→sample_tokens，前后同步）。
请求类型：chat-sys = chatcmpl-*，rt = rt-*/resp*，vws 回答 = video-*（非 warmup），vws 预热 = video-warmup-*。
会话按请求类型的连续段切分（与 scripts/run_g6_v2_breakdown_cuda.sh vo 段的顺序相同：short/xlong × 2 轮 × chat-sys, vws, rt）。
用法：python scripts/probes/g6_breakdown_vo.py <shim.log> --json out.json
"""
import json
import statistics as st
import sys
from collections import defaultdict


def kind_of(rid):
    if rid.startswith("video-warmup"):
        return "vws-warm"
    if rid.startswith("video-"):
        return "vws"
    if rid.startswith("chatcmpl"):
        return "chat-sys"
    return "rt"


def kv(d):
    return dict(x.split("=", 1) for x in d.split() if "=" in x)


def main():
    path = sys.argv[1]
    lookups, enc, steps = {}, [], []
    order = []
    for line in open(path):
        t, pid, k, d = line.rstrip("\n").split("\t", 3)
        t = float(t)
        if k == "prefix_lookup":
            f = kv(d)
            rid = f["req"]
            if rid not in lookups:
                order.append(rid)
            lookups[rid] = {"t": t, "prompt": int(f["prompt"]), "hit": int(f["hit"])}
        elif k == "mm_encoder":
            f = kv(d)
            enc.append({"t": t, "pid": pid, "items": int(f["items"]), "reqs": f["reqs"].split(","), "ms": float(f.get("ms", "nan"))})
        elif k == "step":
            f = kv(d)
            toks = {}
            for x in f["toks"].split(","):
                r, n = x.rsplit(":", 1)
                toks[r] = int(n)
            steps.append({"t": t, "pid": pid, "ms": float(f["ms"]), "toks": toks})
    # 只用一个 TP rank 的步与编码器记录（两个 rank 同步执行）
    pid0 = min({s["pid"] for s in steps}) if steps else None
    steps = [s for s in steps if s["pid"] == pid0]
    epid = min({e["pid"] for e in enc}) if enc else None
    enc = [e for e in enc if e["pid"] == epid]
    # 会话切分：按回答类型的连续段（预热归到所在的 vws 段）
    sessions, cur_kind = [], None
    for rid in order:
        k = kind_of(rid)
        base = "vws" if k == "vws-warm" else k
        if base != cur_kind:
            sessions.append({"kind": base, "rids": []}); cur_kind = base
        sessions[-1]["rids"].append(rid)
    instrs = (sys.argv[sys.argv.index("--instrs") + 1].split(",") if "--instrs" in sys.argv
              else ["short"] * 6 + ["xlong"] * 6)
    agg = defaultdict(lambda: defaultdict(list))
    for n, s in enumerate(sessions):
        instr = instrs[n] if n < len(instrs) else "?"
        answers = [r for r in s["rids"] if kind_of(r) != "vws-warm"][1:]   # 去掉每会话第一次
        warms = [r for r in s["rids"] if kind_of(r) == "vws-warm"]
        for group, rids in (("answer", answers), ("warm", warms)):
            for rid in rids:
                L = lookups[rid]
                key20 = rid[:20]
                pre = [x for x in steps if x["toks"].get(key20, 0) > 1]
                dec = [x for x in steps if x["toks"].get(key20, 0) == 1]
                e = [x for x in enc if key20 in x["reqs"]]
                a = agg[f"{s['kind']} {instr} {group}"]
                a["prompt"].append(L["prompt"]); a["hit"].append(L["hit"]); a["new"].append(L["prompt"] - L["hit"])
                a["prefill_step_ms"].append(sum(x["ms"] for x in pre))
                a["prefill_steps"].append(len(pre))
                a["enc_items"].append(sum(x["items"] for x in e)); a["enc_ms"].append(sum(x["ms"] for x in e))
                if dec:
                    a["decode_step_ms"].append(st.median(x["ms"] for x in dec))
    out = {k: {m: round(st.median(v), 1) for m, v in a.items()} | {"n": len(a["prompt"])} for k, a in agg.items()}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
