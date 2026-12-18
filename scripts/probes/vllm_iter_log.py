"""解析 vLLM --log-stats + enable_logging_iteration_details 的每步日志（server.log 里的 "Iteration(i): ..." 行）。
把每个含上下文 token 的步归类：后面跟着生成步的是一次回答的 prefill（回答），否则是 max_tokens=1 的预热。
按会话顺序切段（每会话 --per-session 次回答），输出每段回答步 / 预热步的上下文 token 与耗时中位数。
用法：python scripts/probes/vllm_iter_log.py <server.log> --sessions "chat-sys:short,vws:short,..." [--per-session 20]
"""
import argparse
import json
import re
import statistics as st

PAT = re.compile(r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, (\d+) generation requests, "
                 r"(\d+) generation tokens, iteration elapsed time: ([0-9.]+) ms(?:.*?encoder inputs: (\d+), encoder output embeddings: (\d+))?")


def steps(path):
    out = []
    for line in open(path, errors="replace"):
        m = PAT.search(line)
        if m:
            g = m.groups()
            out.append({"i": int(g[0]), "ctx_req": int(g[1]), "ctx": int(g[2]), "gen_req": int(g[3]), "gen": int(g[4]),
                        "ms": float(g[5]), "enc_in": int(g[6] or 0), "enc_tok": int(g[7] or 0)})
    # 两个 TP rank 可能各打一行：按 iteration 序号去重（取第一行）
    seen, uniq = set(), []
    for s in out:
        if s["i"] in seen:
            continue
        seen.add(s["i"]); uniq.append(s)
    return uniq


def classify(ss):
    """回答 = 上下文步后紧跟生成步；预热 = 上下文步后没有生成步（max_tokens=1，prefill 出的就是唯一 token）。"""
    res = []
    for k, s in enumerate(ss):
        if s["ctx"] == 0:
            continue
        nxt = ss[k + 1] if k + 1 < len(ss) else None
        kind = "answer" if (nxt and nxt["gen"] > 0 and nxt["ctx"] == 0) else "warm"
        dec = []
        j = k + 1
        while j < len(ss) and ss[j]["gen"] > 0 and ss[j]["ctx"] == 0:
            dec.append(ss[j]["ms"]); j += 1
        res.append({**s, "kind": kind, "decode_ms": dec})
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--sessions", required=True)
    p.add_argument("--per-session", type=int, default=20)
    p.add_argument("--json")
    a = p.parse_args()
    cl = classify(steps(a.log))
    names = a.sessions.split(",")
    answers = [i for i, c in enumerate(cl) if c["kind"] == "answer"]
    print(f"上下文步 {len(cl)}，其中回答 {len(answers)}，期望 {len(names) * a.per_session}")
    out = {}
    for n, name in enumerate(names):
        lo = answers[n * a.per_session] if n * a.per_session < len(answers) else None
        hi = answers[(n + 1) * a.per_session] if (n + 1) * a.per_session < len(answers) else len(cl)
        if lo is None:
            break
        seg = cl[lo:hi]
        ans = [c for c in seg if c["kind"] == "answer"][1:]   # 去掉第一次（冷）
        warm = [c for c in seg if c["kind"] == "warm"]
        r = {"answers": len(ans) + 1, "warms": len(warm),
             "answer_ctx_tokens": st.median(c["ctx"] for c in ans), "answer_prefill_ms": round(st.median(c["ms"] for c in ans), 1),
             "answer_enc_inputs": st.median(c["enc_in"] for c in ans),
             "decode_step_ms": round(st.median(d for c in ans for d in c["decode_ms"]), 2) if ans else None}
        if warm:
            r.update(warm_ctx_tokens=st.median(c["ctx"] for c in warm), warm_ms=round(st.median(c["ms"] for c in warm), 1),
                     warm_enc_inputs=st.median(c["enc_in"] for c in warm))
        out.setdefault(name, []).append(r)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
