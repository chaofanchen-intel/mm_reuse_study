"""M* request_stats.log（run_g6_phase_multi_cuda.sh LOGSTATS=1）：按到达先后拆开三路同步的请求时间线。

日志里每个请求一块，按完成顺序追加。脚本按实验的固定顺序切段：
热身 4 个请求；之后每个会话先 CFG0（单路）再 CFG1（三路同步），每路每秒 2 个请求（1 个预热 + 1 个回答）。
回答 = 输入里 2 张图。三路同步段里的回答每 3 个一组（一次提问同时来 3 个），组内的次序就是完成先后。
用法：python3 -m bench.phase_stats_rank <request_stats.log> --sessions 2 --ticks 20
"""
import argparse
import json
import re
import statistics as st

SEG = re.compile(r"^\s{3}(\S.*?)\s{2,}([\d.]+) ms$")
IMG = re.compile(r"^\s+image\s+x(\d+)\s")
WALK = re.compile(r"^\s{5}(\S+)\s+n=(\d+)\s+([\d.]+)\s+\(\s*([\d.]+)\)\s+([\d.]+)\s+\(\s*([\d.]+)\)")
NODE = re.compile(r"^\s{3}(\w+)\s*$")


def parse(path):
    blocks = []
    for b in open(path).read().split(" Request profile: ")[1:]:
        d, node, imgs = {}, None, 0
        for line in b.splitlines():
            if (m := IMG.match(line)):
                imgs = int(m[1])
            elif (m := WALK.match(line)):
                d[f"{node}:{m[1]}"] = float(m[3])
            elif (m := NODE.match(line)):
                node = m[1]
            elif (m := SEG.match(line)):
                d[m[1].strip()] = float(m[2])
        d["imgs"] = imgs
        blocks.append(d)
    return blocks


def med(xs):
    return round(st.median(xs), 1) if xs else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--sessions", type=int, default=2)
    p.add_argument("--ticks", type=int, default=20)
    p.add_argument("--skip", type=int, default=4)
    p.add_argument("--warm", type=int, default=4)
    p.add_argument("--json", default="", help="另存为 JSON：{键: {single, ranks}}")
    a = p.parse_args()
    out = {}
    bl = parse(a.log)
    per1, per3 = 2 * a.ticks, 3 * 2 * a.ticks
    i = a.warm
    single, sync = [], []
    for _ in range(a.sessions):
        single += bl[i:i + per1]; i += per1
        sync += bl[i:i + per3]; i += per3
    print(f"块数 {len(bl)}，用到 {i}，单路 {len(single)}，三路同步 {len(sync)}")
    ans1 = [b for b in single if b["imgs"] == 2]
    ans3 = [b for b in sync if b["imgs"] == 2]
    keys = ["recv → preprocess done", "conductor ingest → first chunk", "worker span (same-host clocks)", "total",
            "vision_encoder:prefill_vision", "Thinker:prefill_vision", "Thinker:thinker_mixed", "Thinker:thinker_text_decode"]
    print(f"回答：单路 {len(ans1)}，三路同步 {len(ans3)}")
    print(f"{'':<34}{'单路':>8}  三路同步 按完成先后 第1 / 2 / 3")
    groups = [ans3[k:k + 3] for k in range(0, len(ans3) - 2, 3)]
    groups = [g for n, g in enumerate(groups) if n % a.ticks >= a.skip]
    for k in keys:
        one = med([b[k] for b in ans1 if k in b])
        ranks = [med([g[r][k] for g in groups if len(g) == 3 and k in g[r]]) for r in range(3)]
        print(f"{k:<34}{str(one):>8}  {ranks}")
        out[k] = {"single": one, "ranks": ranks}
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
