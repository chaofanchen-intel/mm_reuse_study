"""vLLM-Omni 多路：同时到达的回答在引擎里是否被并成一批（每个编码步覆盖几个请求）。

读 serve_vllm_omni_cuda.sh --shim count 的 shim.log（mm_encoder 行：每个调度步一行，reqs= 本步编码的请求 id 前缀，逗号分隔；
TP>1 时每个 rank 各一行，只取一个 pid）与 run_g6_phase_multi_cuda.sh 的 rec-p*-c*.jsonl（每次提问的绝对时刻 t_abs）。
只看每次提问后 400 ms 内的编码步（回答的那一簇；预热在提问之间）。

用法：python3 scripts/probes/g6_step_pack.py results/g6-rt6-b384/5880/vo-final6-b384 [--json out.json]
输出：{"<相位>:<臂>": {"calls": N, "covers": {"1": n1, "2": n2, ...}}}
"""
import argparse
import collections
import glob
import json
import os
import re


def load_shim(path):
    rows = []
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4 and p[2] == "mm_encoder":
            m = re.search(r"reqs=(\S+)", p[3])
            rows.append((float(p[0]), p[1], m.group(1).split(",") if m else []))
    if not rows:
        return []
    pid = min(r[1] for r in rows)
    return [(t, reqs) for t, q, reqs in rows if q == pid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--json")
    a = ap.parse_args()
    enc = load_shim(os.path.join(a.dir, "server", "shim.log"))
    out = {}
    for f in sorted(glob.glob(os.path.join(a.dir, "rec-p*-c0.jsonl"))):
        cfg = re.search(r"rec-p(.+)-c0\.jsonl", f).group(1)
        ticks = collections.defaultdict(list)   # 臂 → 各次提问时刻（所有路）
        for g in glob.glob(os.path.join(a.dir, f"rec-p{cfg}-c*.jsonl")):
            for line in open(g):
                r = json.loads(line)
                if "requests" in r:
                    ticks[r["mode"]] += [q["t_abs"] for q in r["requests"] if q.get("t_abs")]
        for mode, ts in ticks.items():
            ts = sorted(ts)
            cov = collections.Counter()
            seen = set()
            for t0 in ts:
                for t, reqs in enc:
                    if t0 <= t <= t0 + 0.4 and t not in seen:
                        seen.add(t)
                        cov[len(set(reqs))] += 1
            out[f"{cfg}:{mode}"] = {"calls": sum(cov.values()), "covers": {str(k): v for k, v in sorted(cov.items())}}
    for k, v in out.items():
        print(f"{k:28s} 编码步 {v['calls']:4d}  覆盖请求数分布 {v['covers']}")
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
