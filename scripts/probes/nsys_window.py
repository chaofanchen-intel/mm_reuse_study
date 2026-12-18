"""一次回答窗口里，每个线程的 CUDA API 调用与 NVTX 区间（看 GPU 空闲时主机在干什么）。
python scripts/probes/nsys_window.py prof.sqlite records.jsonl --turn 1 [--from 60 --to 90]（ms，相对发出提问）"""
import argparse, json, sqlite3
from collections import defaultdict
p = argparse.ArgumentParser(); p.add_argument("db"); p.add_argument("records")
p.add_argument("--turn", type=int, default=1); p.add_argument("--nth", type=int, default=0)
p.add_argument("--from", dest="lo", type=float, default=0); p.add_argument("--to", dest="hi", type=float, default=200)
p.add_argument("--min", type=float, default=0.05, help="ms：短于它的区间不打印")
a = p.parse_args()
con = sqlite3.connect(a.db)
names = dict(con.execute("SELECT id, value FROM StringIds"))
t0 = con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
tn = {r[0]: names.get(r[1], "") for r in con.execute("SELECT globalTid, nameId FROM ThreadNames")}
hits = []
for line in open(a.records):
    r = json.loads(line)
    if "_meta" in r: continue
    for q in r["requests"]:
        if q["index"] == a.turn and q.get("t_abs"): hits.append(q["t_abs"] * 1e9 - t0)
t = hits[a.nth]
lo, hi = t + a.lo * 1e6, t + a.hi * 1e6
ev = defaultdict(list)
for s, e, txt, tid in con.execute("SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)), globalTid FROM NVTX_EVENTS WHERE end > ? AND start < ?", (lo, hi)):
    if e and (e - s) / 1e6 >= a.min: ev[tid].append((s, e, "nvtx " + (txt or "")))
for s, e, nid, tid in con.execute("SELECT start, end, nameId, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE end > ? AND start < ?", (lo, hi)):
    if (e - s) / 1e6 >= a.min: ev[tid].append((s, e, "api  " + names.get(nid, str(nid))))
for tid, xs in sorted(ev.items(), key=lambda kv: min(x[0] for x in kv[1])):
    print(f"== thread {tid >> 24 & 0xffffff}:{tid & 0xffffff} {tn.get(tid, '')}")
    for s, e, n in sorted(xs)[:80]:
        print(f"   {(s - t) / 1e6:8.2f} → {(e - t) / 1e6:8.2f} ({(e - s) / 1e6:6.2f})  {n[:90]}")
