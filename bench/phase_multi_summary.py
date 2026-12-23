"""汇总 scripts/run_g6_phase_multi_cuda.sh 的结果（受控到达相位的多路实验）。

每个 <state>/rec-p<相位>-c<路>.jsonl：一路一个文件，里面每个会话（SESSIONS 个）一条记录。
输出，按 (state, 相位配置)：
  稳态首 token 中位 / p90（第 SKIP 次回答之后，全部路合并）、答对数、
  到达错开（同一秒内各路 t_abs 最大差）、按到达先后第 1/2/3 个请求的中位首 token。
用法：python3 -m bench.phase_multi_summary results/g6-phase-multi/5880 [--skip 4]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import statistics as st


def load(state_dir: str) -> dict[str, dict[int, list[dict]]]:
    """(相位配置, 臂) → 路号 → 会话记录列表（同一文件里可能有几种臂：vws+W、rt+W …，按记录的 mode 分开）"""
    out: dict[tuple, dict[int, list[dict]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(os.path.join(state_dir, "rec-p*-c*.jsonl"))):
        m = re.search(r"rec-p([\d_]+)-c(\d+)\.jsonl$", path)
        cfg, cam = m[1], int(m[2])
        for line in open(path):
            if line.strip():
                rec = json.loads(line)
                if "_meta" not in rec:
                    out[(cfg, rec["mode"])][cam].append(rec)
    return out


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summarize(state_dir: str, skip: int) -> list[dict]:
    rows = []
    data = load(state_dir)
    for cfg, mode in sorted(data, key=lambda c: (c[1], len(c[0].split("_")), c[0])):
        cams = data[(cfg, mode)]
        n_cam = len(cams)
        all_ms, wrong, total = [], 0, 0
        by_slot = collections.defaultdict(dict)   # (会话序号, 回答序号) → 路 → 请求
        for cam, recs in cams.items():
            for si, rec in enumerate(recs):
                for q in rec["requests"]:
                    if q["index"] < skip:
                        continue
                    total += 1
                    wrong += 0 if q.get("correct") else 1
                    if q.get("ttft_ms") is not None:
                        all_ms.append(q["ttft_ms"])
                        by_slot[(si, q["index"])][cam] = q
        spread, by_rank = [], collections.defaultdict(list)
        for cs in by_slot.values():
            if len(cs) == n_cam and n_cam > 1:
                ts = sorted((q["t_abs"], q["ttft_ms"]) for q in cs.values())
                spread.append((ts[-1][0] - ts[0][0]) * 1000)
                for r, (_, ms) in enumerate(ts):
                    by_rank[r].append(ms)
        rows.append({
            "cfg": cfg, "mode": mode, "cams": n_cam, "n": len(all_ms), "wrong": wrong, "total": total,
            "median": st.median(all_ms) if all_ms else None, "p90": pct(all_ms, 0.9) if all_ms else None,
            "spread": st.median(spread) if spread else None,
            "rank": [round(st.median(by_rank[r])) for r in range(n_cam)] if spread else None,
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--skip", type=int, default=4, help="跳过每个会话的前几次回答")
    p.add_argument("--json", default="", help="另存为 JSON：{state: [行, …]}")
    a = p.parse_args()
    js = {}
    for state in sorted(os.listdir(a.root)):
        sd = os.path.join(a.root, state)
        if not os.path.isdir(sd) or not glob.glob(os.path.join(sd, "rec-p*")):
            continue
        print(f"== {state}")
        print(f"  {'相位(ms)':<12}{'路数':>4}{'n':>5}{'答错':>5}{'中位':>7}{'p90':>7}{'到达错开':>9}   按到达先后（ms）")
        rows = summarize(sd, a.skip)
        js[state] = rows
        for r in rows:
            sp = "-" if r["spread"] is None else f"{r['spread']:.0f}"
            rk = "-" if r["rank"] is None else " / ".join(map(str, r["rank"]))
            print(f"  {r['mode']:<7}{r['cfg'].replace('_', ','):<12}{r['cams']:>4}{r['n']:>5}{r['wrong']:>5}"
                  f"{r['median']:>7.0f}{r['p90']:>7.0f}{sp:>9}   {rk}")

    if a.json:
        json.dump(js, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
