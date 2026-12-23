#!/usr/bin/env python3
"""Where do simultaneous vLLM-Omni requests wait? (2026-12-21, results/g6-rt6-multidiag)

Input: one run of scripts/run_g6_phase_multi_cuda.sh with DIAG=1 VO_SHIM=count and the temporary marks installed
(results/g6-rt6/diag-full.diff): rec-p<cfg>-c<cam>.jsonl, diag.log, server/shim.log.

For every answer slot of a multi-stream config (same session, same answer index on all streams) the requests are
sorted by each event independently and the medians are reported per arrival rank, relative to the earliest client send:
  recv   the session layer reads the trigger (vws.recv / rt.rx response.create)
  gen    engine.generate is called (vws.gen / rt.gen; carries the request id)
  sched  the scheduler first looks the request up (shim prefix_lookup)
  enc    the encoder call that covered the request (shim mm_encoder, TP rank with the lower pid)
  first  first text delta at the client
Also counts how many requests each encoder call covered (1 = one at a time, 3 = all together).
Usage: python3 scripts/probes/g6_multi_diag.py <state dir> [--skip 4]
"""
import argparse
import bisect
import collections
import glob
import json
import os
import re
import statistics as st

p = argparse.ArgumentParser()
p.add_argument("d")
p.add_argument("--skip", type=int, default=4)
a = p.parse_args()

diag = []
for line in open(os.path.join(a.d, "diag.log")):
    f = line.rstrip("\n").split("\t")
    diag.append((float(f[0]), f[1], f[2] if len(f) > 2 else ""))
diag.sort()
times = [x[0] for x in diag]
look, enc_calls = {}, []
pids = collections.Counter()
for line in open(os.path.join(a.d, "server", "shim.log")):
    f = line.rstrip("\n").split("\t")
    if len(f) < 4:
        continue
    if f[2] == "prefix_lookup":
        kv = dict(x.split("=", 1) for x in f[3].split())
        look.setdefault(kv["req"], float(f[0]))
    elif f[2] == "mm_encoder":
        kv = dict(x.split("=", 1) for x in f[3].split())
        enc_calls.append((float(f[0]), int(f[1]), int(kv["items"]), kv["reqs"].split(",")))
        pids[int(f[1])] += 1
pid0 = min(pids) if pids else None
enc_calls = [c for c in enc_calls if c[1] == pid0]


def window(t0, tag, lo=-0.05, hi=0.8, rid_prefix=None):
    i = bisect.bisect_left(times, t0 + lo)
    out = []
    while i < len(diag) and diag[i][0] < t0 + hi:
        if diag[i][1] == tag and (rid_prefix is None or diag[i][2] == rid_prefix):
            out.append(diag[i])
        i += 1
    return out


recs = collections.defaultdict(lambda: collections.defaultdict(list))  # (cfg, mode) -> cam -> [session recs]
for path in sorted(glob.glob(os.path.join(a.d, "rec-p*-c*.jsonl"))):
    m = re.search(r"rec-p([\d_]+)-c(\d+)\.jsonl$", path)
    for line in open(path):
        r = json.loads(line)
        if "_meta" not in r:
            recs[(m[1], r["mode"])][int(m[2])].append(r)

out = {}
for (cfg, mode), cams in sorted(recs.items()):
    n = len(cams)
    slots = collections.defaultdict(dict)
    for cam, rs in cams.items():
        for si, r in enumerate(rs):
            for q in r["requests"]:
                if q["index"] >= a.skip and q.get("ttft_ms") is not None:
                    slots[(si, q["index"])][cam] = q
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    covered = []
    for qs in slots.values():
        if len(qs) != n:
            continue
        t0 = min(q["t_abs"] for q in qs.values())
        last = max(q["t_abs"] + q["ttft_ms"] / 1e3 for q in qs.values())
        if mode.startswith("vws"):
            recv = [x[0] for x in window(t0, "vws.recv")]
            gens = window(t0, "vws.gen")
        else:
            recv = [x[0] for x in window(t0, "rt.rx", rid_prefix="response.create")]
            gens = window(t0, "rt.gen")
        gens = [g for g in gens if g[0] <= last][:n]
        sched = sorted(next((v for k, v in look.items() if k.startswith(g[2])), float("nan")) for g in gens)
        encs = []
        for g in gens:
            hit = next((c for c in enc_calls if c[0] >= g[0] - 0.01 and c[0] <= last and any(g[2].startswith(r[:20]) or r.startswith(g[2][:20]) for r in c[3])), None)
            if hit:
                encs.append(hit[0])
                covered.append(len(hit[3]))
        first = sorted(q["t_abs"] + q["ttft_ms"] / 1e3 for q in qs.values())
        for name, ts in (("recv", sorted(recv)[:n]), ("gen", sorted(g[0] for g in gens)), ("sched", sched), ("enc", sorted(encs)), ("first", first)):
            for k, t in enumerate(ts):
                rows[name][k].append((t - t0) * 1e3)
    res = {name: [round(st.median(v[k]), 1) if v[k] else None for k in range(n)] for name, v in rows.items()}
    res["encoder_call_covers"] = dict(collections.Counter(covered))
    res["slots"] = len([1 for qs in slots.values() if len(qs) == n])
    out[f"{cfg}:{mode}"] = res
    print(f"{cfg:<12}{mode:<7} slots={res['slots']}  encoder call covers {res['encoder_call_covers']}")
    for name in ("recv", "gen", "sched", "enc", "first"):
        if name in res:
            print(f"    {name:<6}" + " / ".join("-" if x is None else f"{x:6.1f}" for x in res[name]))
json.dump(out, open(os.path.join(a.d, "multidiag.json"), "w"), ensure_ascii=False, indent=1)
