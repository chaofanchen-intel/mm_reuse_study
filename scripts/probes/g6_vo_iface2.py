#!/usr/bin/env python3
"""Per-answer server-side breakdown of vLLM-Omni video stream (vws*) and realtime (rt*) answers, 2026-12-21.

Extends g6_vo_iface.py with the realtime patch V6 marks (results/g6-rt6/diag-full.diff, temporary).
Inputs in <dir>: records.jsonl (client: t_abs = trigger sent, ttft_ms), diag.log (server marks),
server/shim.log (engine: prefix_lookup = the scheduler first sees the request).

Segments (medians over steady-state answers; the first answer of each session is dropped):
  vws: send->recv, recv->cancel, cancel->ready (frames decoded), ready->built (render), built->gen, gen->sched, sched->first
  rt : send->recv (response.create read by the server; includes the image item handled before it),
       recv->cancel (warm-up cancelled), cancel->ready (V6: images decoded), ready->built (probe + render),
       built->gen (response.created / output_item / content_part events, parser), gen->sched, sched->first
  rt item (the image item sent just before response.create): item_rx->echoed (validate + echo twice),
       echoed->end (V5: start warm-up; V6: start decode), end->resp_rx
Usage: python3 scripts/probes/g6_vo_iface2.py <dir> [<dir> ...]   writes iface2.json in each dir.
"""
import bisect
import json
import statistics
import sys
from pathlib import Path


def load(d: Path):
    diag = []
    for line in open(d / "diag.log"):
        p = line.rstrip("\n").split("\t")
        diag.append((float(p[0]), p[1], p[2] if len(p) > 2 else ""))
    diag.sort()
    look = {}
    shim = d / "server/shim.log"
    if shim.exists():
        for line in open(shim):
            p = line.rstrip("\n").split("\t")
            if len(p) > 3 and p[2] == "prefix_lookup":
                kv = dict(x.split("=", 1) for x in p[3].split())
                look.setdefault(kv["req"].rsplit("-", 1)[0], (float(p[0]), int(kv["prompt"]), int(kv["hit"])))
    return diag, look


def analyse(d: Path) -> dict:
    diag, look = load(d)
    times = [x[0] for x in diag]

    def after(t, tag, limit=1.0, rid=None):
        i = bisect.bisect_left(times, t)
        while i < len(diag) and diag[i][0] < t + limit:
            if diag[i][1] == tag and (rid is None or diag[i][2] == rid):
                return diag[i]
            i += 1
        return None

    def before(t, tag, limit=0.6, rid=None):
        i = bisect.bisect_left(times, t) - 1
        while i >= 0 and diag[i][0] > t - limit:
            if diag[i][1] == tag and (rid is None or diag[i][2] == rid):
                return diag[i]
            i -= 1
        return None

    rows: dict[str, list[dict]] = {}
    for line in open(d / "records.jsonl"):
        r = json.loads(line)
        if "requests" not in r:
            continue
        mode = r["mode"]
        if not (mode.startswith("rt") or mode.startswith("vws")):
            continue
        for q in r["requests"][1:]:
            if q.get("error") or q.get("ttft_ms") is None or q.get("t_abs") is None:
                continue
            t0 = q["t_abs"]
            first = t0 + q["ttft_ms"] / 1e3
            row = {"ttft": q["ttft_ms"]}
            if mode.startswith("vws"):
                recv = after(t0 - 0.05, "vws.recv")
                canc = recv and after(recv[0], "vws.warm_cancelled")
                ready = canc and after(canc[0], "vws.frames_ready")
                ps = ready and after(ready[0], "vws.preprocess_start")
                built = ps and after(ps[0], "vws.preprocess_done")
                gen = built and after(built[0], "vws.gen")
                if not gen:
                    continue
                marks = [t0, recv[0], canc[0], ready[0], built[0], gen[0]]
                names = ["send->recv", "recv->cancel", "cancel->ready", "ready->built", "built->gen"]
            else:
                rx = after(t0 - 0.05, "rt.rx", rid="response.create")
                recv = rx and after(rx[0], "rt.recv")
                canc = recv and after(recv[0], "rt.warm_cancelled")
                ready = canc and (after(canc[0], "rt.frames_ready", 0.5) or canc)
                built = ready and after(ready[0], "rt.built")
                gen = built and after(built[0], "rt.gen")
                if not gen:
                    continue
                marks = [t0, recv[0], canc[0], ready[0], built[0], gen[0]]
                names = ["send->recv", "recv->cancel", "cancel->ready", "ready->built", "built->gen"]
                cs = after(built[0], "rt.created_sent")
                ev = after(built[0], "rt.events_sent")
                if cs and ev and cs[0] <= ev[0] <= gen[0]:
                    row["built->created_sent"] = (cs[0] - built[0]) * 1e3
                    row["created_sent->events_sent"] = (ev[0] - cs[0]) * 1e3
                    row["events_sent->gen"] = (gen[0] - ev[0]) * 1e3
                # the image item handled just before response.create
                item_rx = before(rx[0], "rt.rx", rid="conversation.item.create")
                st = item_rx and after(item_rx[0], "rt.item.start", 0.3)
                ec = st and after(st[0], "rt.item.echoed", 0.5)
                en = ec and after(ec[0], "rt.item.end", 0.5)
                if en:
                    row["item_rx-send"] = (item_rx[0] - t0) * 1e3
                    row["item_rx->echoed"] = (ec[0] - item_rx[0]) * 1e3
                    row["echoed->end"] = (en[0] - ec[0]) * 1e3
                    row["end->resp_rx"] = (rx[0] - en[0]) * 1e3
                    row["resp_rx->recv"] = (recv[0] - rx[0]) * 1e3
            rid = gen[2]
            key = next((k for k in look if k.startswith(rid)), None) if rid else None
            if key is not None:
                lt, prompt, hit = look[key]
                marks.append(lt)
                names.append("gen->sched")
                row["new_tokens"] = prompt - hit
                row["sched->first"] = (first - lt) * 1e3
            for nm, a, b in zip(names, marks, marks[1:]):
                row[nm] = (b - a) * 1e3
            rows.setdefault(mode, []).append(row)
    out = {}
    for mode, rs in sorted(rows.items()):
        keys = sorted({k for x in rs for k in x})
        out[mode] = {k: round(statistics.median(x[k] for x in rs if k in x), 1) for k in keys}
        out[mode]["n"] = len(rs)
    return out


ORDER = ["send->recv", "recv->cancel", "cancel->ready", "ready->built", "built->gen", "gen->sched", "sched->first",
         "ttft", "new_tokens", "item_rx-send", "item_rx->echoed", "echoed->end", "end->resp_rx", "resp_rx->recv",
         "built->created_sent", "created_sent->events_sent", "events_sent->gen", "n"]

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        d = Path(arg)
        out = analyse(d)
        json.dump(out, open(d / "iface2.json", "w"), ensure_ascii=False, indent=1)
        print(d)
        for mode, o in out.items():
            print(f"  {mode:9s} " + " ".join(f"{k}={o[k]}" for k in ORDER if k in o))
