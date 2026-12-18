#!/usr/bin/env python3
"""Break vLLM-Omni video-stream (vws) and realtime (rt) answers into server-side segments.

Inputs (one run of scripts/run_g6_final_cuda.sh with VO_SHIM=count DIAG=1):
  records.jsonl     client: per answer t_abs (trigger sent, wall clock) and ttft_ms
  diag.log          temporary server marks (time, tag, request id), see diag.diff
  server/shim.log   engine marks: prefix_lookup (scheduler sees the request), ecm_check, mm_encoder

Per answer (steady state: first answer of each session dropped):
  send->recv        client sends the trigger -> server handler sees it
  recv->cancel      wait for the running prewarm to be cancelled
  cancel->ready     vws: wait for frames decoded on arrival; rt: truncation probe
  ready->built      vws: chat render + HF processor (frames already PIL); rt: chat render (_build_full_prompt)
  built->gen        hand-off to engine.generate (rt: response.created event, task spawn)
  gen->sched        engine input processing + IPC until the scheduler's first prefix lookup
  sched->first      schedule, vision encoder, Thinker prefill, first token back to the client
Writes iface.json next to records.jsonl.
"""
import bisect, json, statistics, sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/g6-vo-iface/5880/vo-final")
diag = []
for l in open(d / "diag.log"):
    p = l.rstrip("\n").split("\t")
    diag.append((float(p[0]), p[1], p[2] if len(p) > 2 else ""))
diag.sort()
times = [x[0] for x in diag]

look = {}  # request-id prefix -> (t, prompt, hit)
ecm = {}
for l in open(d / "server/shim.log"):
    p = l.rstrip("\n").split("\t")
    if p[2] == "prefix_lookup":
        kv = dict(x.split("=", 1) for x in p[3].split())
        look.setdefault(kv["req"].rsplit("-", 1)[0], (float(p[0]), int(kv["prompt"]), int(kv["hit"])))
    elif p[2] == "ecm_check":
        kv = dict(x.split("=", 1) for x in p[3].split())
        ecm.setdefault(kv["req"], []).append(kv["hit"] == "True")


def after(t, tag, limit=1.0):
    i = bisect.bisect_left(times, t)
    while i < len(diag) and diag[i][0] < t + limit:
        if diag[i][1] == tag:
            return diag[i]
        i += 1
    return None


SEG = ["send->recv", "recv->cancel", "cancel->ready", "ready->built", "built->gen", "gen->sched", "sched->first"]
rows = {}
for l in open(d / "records.jsonl"):
    r = json.loads(l)
    if "requests" not in r or r["mode"] not in ("vws", "vws+W", "rt", "rt+W"):
        continue
    pre = "vws." if r["mode"].startswith("vws") else "rt."
    for q in r["requests"][1:]:
        if q.get("error") or q.get("ttft_ms") is None:
            continue
        t0 = q["t_abs"]
        first = t0 + q["ttft_ms"] / 1e3
        recv = after(t0 - 0.05, pre + "recv")
        if not recv:
            continue
        canc = after(recv[0], pre + "warm_cancelled")
        ready = after(canc[0], pre + ("frames_ready" if pre == "vws." else "probed"))
        if pre == "vws.":
            ps = after(ready[0], "vws.preprocess_start")
            built = after(ps[0], "vws.preprocess_done")
        else:
            built = after(ready[0], "rt.built")
        gen = after(built[0], pre + "gen")
        rid = gen[2]
        key = next((k for k in look if k.startswith(rid)), None)
        if key is None:
            continue
        lt, prompt, hit = look[key]
        hits = next((v for k, v in ecm.items() if rid.startswith(k) or k.startswith(rid[:24])), [])
        ts = [t0, recv[0], canc[0], ready[0], built[0], gen[0], lt, first]
        seg = [(b - a) * 1e3 for a, b in zip(ts, ts[1:])]
        rows.setdefault(r["mode"], []).append(dict(zip(SEG, seg), ttft=q["ttft_ms"], new=prompt - hit,
                                                   ecm_hit=sum(hits), ecm_n=len(hits)))

# 可选：realtime 条目级计时（rt.rx / rt.item.*，只在带这些标记的那次运行里有）
items = {}
for l in open(d / "records.jsonl"):
    r = json.loads(l)
    if "requests" not in r or not r["mode"].startswith("rt"):
        continue
    for q in r["requests"][1:]:
        t0 = q["t_abs"]
        rx = [x for x in diag if x[1] == "rt.rx" and t0 - 0.2 < x[0] < t0 + 0.5]
        resp = next((x for x in rx if x[2] == "response.create"), None)
        it = [x for x in rx if x[2] == "conversation.item.create" and resp and x[0] < resp[0]]
        if not resp or not it:
            continue
        st_ = after(it[-1][0], "rt.item.start", 0.2)
        ec = after(st_[0], "rt.item.echoed", 0.5) if st_ else None
        en = after(ec[0], "rt.item.end", 0.5) if ec else None
        if not en:
            continue
        items.setdefault(r["mode"], []).append({"item_rx_after_send": (it[-1][0] - t0) * 1e3, "echo": (ec[0] - st_[0]) * 1e3,
                                                "warm_start": (en[0] - ec[0]) * 1e3, "end->resp_rx": (resp[0] - en[0]) * 1e3,
                                                "send->resp_rx": (resp[0] - t0) * 1e3})
out = {}
for m, rs in items.items():
    out["items:" + m] = {k: round(statistics.median(x[k] for x in rs), 1) for k in rs[0]}
    out["items:" + m]["n"] = len(rs)
    print("items", m, out["items:" + m])
for m, rs in rows.items():
    out[m] = {k: round(statistics.median(x[k] for x in rs), 1) for k in SEG + ["ttft", "new", "ecm_hit", "ecm_n"]}
    out[m]["n"] = len(rs)
for m in ("vws", "vws+W", "rt", "rt+W"):
    if m in out:
        o = out[m]
        print(f"{m:6s} n={o['n']:3d} " + " ".join(f"{k}={o[k]:6.1f}" for k in SEG) +
              f" | ttft={o['ttft']} new={o['new']} ecm={o['ecm_hit']}/{o['ecm_n']}")
json.dump(out, open(d / "iface.json", "w"), ensure_ascii=False, indent=1)
