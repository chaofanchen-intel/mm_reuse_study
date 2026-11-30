"""Median per-request timeline of M* --log-stats output (request_stats.log), grouped by request kind.

Kinds: "cold" (the request ran the LLM image prefill, i.e. no full prefix hit) and "hit" (only text prefill + decode).
Resolution is taken from the image input size (larger than THRESH_KIB -> 980). Rows: timeline segments, worker span,
and per (node, walk) "all"/"fwd"/"pre" per exec.
Usage: python -m bench.request_stats_summary <request_stats.log> [...]  (one column group per file)
"""
import re
import statistics
import sys
from collections import defaultdict

THRESH_KIB = 800.0
SEG = re.compile(r"^\s{3}(\S.*?)\s{2,}([\d.]+) ms$")
IMG = re.compile(r"^\s+image\s+x(\d+)\s+([\d.]+) (KiB|MiB|B)")
WALK = re.compile(r"^\s{5}(\S+)\s+n=(\d+)\s+([\d.]+)\s+\(\s*([\d.]+)\)\s+([\d.]+)\s+\(\s*([\d.]+)\)\s+([\d.]+)\s+\(\s*([\d.]+)\)")
NODE = re.compile(r"^\s{3}(\w+)\s*$")


def parse(path):
    out = []
    for block in open(path).read().split(" Request profile: ")[1:]:
        d, node, kib = {}, None, 0.0
        for line in block.splitlines():
            if (m := IMG.match(line)):
                kib = float(m[2]) * {"KiB": 1, "MiB": 1024, "B": 1 / 1024}[m[3]]
            elif (m := WALK.match(line)):
                n = int(m[2])
                d[f"{node}:{m[1]} all/exec"] = float(m[4])
                d[f"{node}:{m[1]} fwd/exec"] = float(m[6])
                d[f"{node}:{m[1]} pre/exec"] = float(m[8])
                d[f"{node}:{m[1]} n"] = n
            elif (m := NODE.match(line)):
                node = m[1]
            elif (m := SEG.match(line)):
                d[m[1].strip()] = float(m[2])
        if kib == 0:
            continue
        kind = "cold" if "LLM:prefill_vit n" in d or "vit_encoder:prefill_vit n" in d else "hit"
        if d.get("LLM:decode n", 0) <= 1 and kind == "cold":
            kind = "cold-warmup"   # W-arm upload request (max_tokens=1)
        out.append((("980" if kib > THRESH_KIB else "512") + " " + kind, d))
    return out


def main():
    for path in sys.argv[1:]:
        groups = defaultdict(list)
        for k, d in parse(path):
            groups[k].append(d)
        print(f"## {path}")
        for k in sorted(groups):
            rows = groups[k]
            keys = sorted({x for d in rows for x in d})
            print(f"\n### {k}  (n={len(rows)})")
            for x in keys:
                vals = [d[x] for d in rows if x in d]
                print(f"  {x:<44} {statistics.median(vals):8.1f}   (n={len(vals)})")
        print()


if __name__ == "__main__":
    main()
