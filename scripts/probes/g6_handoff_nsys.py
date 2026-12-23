"""G6（2026-12-22）：M* 一次回答从发出提问到首 token 的逐段耗时（nsys NVTX + GPU 内核），每段取全部回答的中位数。

每次回答（records 的 t_abs = 客户端发出提问）在 [t0, t0+400 ms] 里找：
  conductor._do_ingest_request；各 worker 的 node[...] walk 区间（GPU 线程）及其中的 prepare_inputs / plan / forward；
  worker 主线程的 process_messages(start_read) / schedule / postprocess（event_sync、runtime）；
  每个 walk 在它的 GPU 线程上发出的 CUDA API → correlationId → 内核与拷贝 → 该 walk 在 GPU 上的首尾时刻。
支持：编码器单独一个节点（3 卡或同卡 2 卡）、合并节点（MSTAR_FUSE_VISION=1，没有 vision_encoder walk）、
指令单独成 walk（MSTAR_SPLIT_LEAD_TEXT=1，Thinker 先一个 prefill_text walk）。
用法：python scripts/probes/g6_handoff_nsys.py prof.sqlite records.jsonl [--json out.json] [--skip 1]
"""
import argparse
import json
import re
import sqlite3
import statistics as st
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("db"); p.add_argument("records")
p.add_argument("--json"); p.add_argument("--skip", type=int, default=1, help="去掉会话里前几次回答")
p.add_argument("--window", type=float, default=400.0)
a = p.parse_args()

con = sqlite3.connect(a.db)
names = dict(con.execute("SELECT id, value FROM StringIds"))
t_start = con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
pid_of = lambda tid: tid >> 24 & 0xFFFFFF
MS = 1e6

turns = []
for line in open(a.records):
    r = json.loads(line)
    if "_meta" in r:
        continue
    for q in r["requests"]:
        if q.get("t_abs") and q.get("ttft_ms") is not None:
            turns.append((q["index"], q["t_abs"] * 1e9 - t_start, q["ttft_ms"]))
turns.sort(key=lambda x: x[1])
turns = [t for t in turns if t[0] > a.skip]

nvtx = []
for s, e, txt, tid in con.execute(
        "SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)), globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"):
    nvtx.append((s, e, txt or "", tid))
nvtx.sort()
api = defaultdict(list)   # tid -> [(start, end, corr)]
for s, e, corr, tid in con.execute("SELECT start, end, correlationId, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
    api[tid].append((s, e, corr))
gpu = {}   # (pid, corr) -> [start, end]
for tbl in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
    for s, e, corr, gp in con.execute(f"SELECT start, end, correlationId, globalPid FROM {tbl}"):
        k = (pid_of(gp), corr)
        g = gpu.setdefault(k, [s, e]); g[0] = min(g[0], s); g[1] = max(g[1], e)

WALK = re.compile(r"worker\[(worker_\d+)\]\.node\[(\w+)\]\.graph_walk\[(\w+)\]")
worker_pid = {}
for s, e, txt, tid in nvtx:
    m = WALK.match(txt)
    if m:
        worker_pid[m.group(1)] = pid_of(tid)


def first(pred, lo, hi=None):
    for ev in nvtx:
        if ev[0] < lo:
            continue
        if hi is not None and ev[0] > hi:
            return None
        if pred(ev):
            return ev
    return None


def inside(outer, name):
    """NVTX ``name`` on the same thread within ``outer``."""
    return first(lambda ev: ev[3] == outer[3] and ev[2] == name and ev[1] <= outer[1] + 1, outer[0], outer[1])


def gpu_span(tid, lo, hi):
    """GPU first start / last end of the work this thread launched in [lo, hi]."""
    pid = pid_of(tid)
    spans = [gpu[(pid, c)] for s, e, c in api.get(tid, ()) if lo <= s <= hi and (pid, c) in gpu]
    if not spans:
        return None
    return min(x[0] for x in spans), max(x[1] for x in spans)


def main_tid(tid):
    pid = pid_of(tid)
    return (tid >> 48 << 48) | (pid << 24) | pid


rows = []
for idx, t0, ttft in turns:
    lo, hi = t0, t0 + a.window * MS
    m = {"ttft": ttft}
    ing = first(lambda ev: ev[2] == "conductor._do_ingest_request", lo, hi)
    if not ing:
        continue
    m["ingest_s"], m["ingest_e"] = (ing[0] - t0) / MS, (ing[1] - t0) / MS
    walks = [ev for ev in nvtx if lo <= ev[0] <= hi and WALK.match(ev[2])]
    enc = next((w for w in walks if "node[vision_encoder]" in w[2]), None)
    thk = [w for w in walks if "node[Thinker]" in w[2] and "decode" not in w[2]]
    if not thk:
        continue
    # Thinker rank 0 = the worker with the lowest index that runs the Thinker
    r0 = min({WALK.match(w[2]).group(1) for w in thk}, key=lambda s: int(s.split("_")[1]))
    thk0 = [w for w in thk if f"[{r0}]" in w[2]]
    last = thk0[-1]                               # the walk that samples the first token
    m["n_thinker_walks"] = len(thk0)
    if enc:
        m["enc_s"], m["enc_e"] = (enc[0] - t0) / MS, (enc[1] - t0) / MS
        g = gpu_span(enc[3], enc[0], enc[1])
        if g:
            m["enc_gpu_s"], m["enc_gpu_e"] = (g[0] - t0) / MS, (g[1] - t0) / MS
        mt = main_tid(enc[3])
        pp = first(lambda ev: ev[3] == mt and ev[2] == "worker.postprocess_batch", enc[0], hi)
        if pp:
            es = inside(pp, "worker.postprocess.event_sync")
            rt = inside(pp, "worker.postprocess.runtime")
            if es:
                m["enc_sync_e"] = (es[1] - t0) / MS
            if rt:
                m["enc_rt_s"], m["enc_rt_e"] = (rt[0] - t0) / MS, (rt[1] - t0) / MS
    # Thinker rank 0 main thread: the step that starts the last prefill walk
    mt0 = main_tid(last[3])
    after = m.get("enc_rt_s", (thk0[-2][1] - t0) / MS if len(thk0) > 1 else m["ingest_e"])
    sr = first(lambda ev: ev[3] == mt0 and ev[2] == "process_new_inputs.start_read", t0 + after * MS, last[0])
    if sr:
        m["thk_read_s"] = (sr[0] - t0) / MS
    sc = first(lambda ev: ev[3] == mt0 and ev[2] == "worker.schedule" and ev[1] - ev[0] > 0.3 * MS, t0 + after * MS, last[0])
    if sc:
        m["thk_sched_s"], m["thk_sched_e"] = (sc[0] - t0) / MS, (sc[1] - t0) / MS
    m["thk_walk_s"], m["thk_walk_e"] = (last[0] - t0) / MS, (last[1] - t0) / MS
    for nm, key in (("worker.gpu_thread.read_check", "read_check"), ("worker.gpu_thread.prepare_inputs", "prepare"),
                    ("engine.declare_step", "declare"), ("engine.admit", "admit"), ("engine.plan.fresh", "plan"),
                    ("engine.preprocess", "preprocess"), ("engine.forward", "forward")):
        ev = inside(last, nm)
        if ev:
            m[f"{key}_s"], m[f"{key}_e"] = (ev[0] - t0) / MS, (ev[1] - t0) / MS
    fw = inside(last, "engine.forward")
    if fw:
        g = gpu_span(last[3], fw[0], fw[1])
        if g:
            m["thk_gpu_s"], m["thk_gpu_e"] = (g[0] - t0) / MS, (g[1] - t0) / MS
    pr = inside(last, "worker.gpu_thread.prepare_inputs")
    if pr:
        g = gpu_span(last[3], pr[0], pr[1])
        if g:
            m["prep_gpu_s"], m["prep_gpu_e"] = (g[0] - t0) / MS, (g[1] - t0) / MS
    pp = first(lambda ev: ev[3] == mt0 and ev[2] == "worker.postprocess_batch", last[0], hi)
    if pp:
        es = inside(pp, "worker.postprocess.event_sync")
        rt = inside(pp, "worker.postprocess.runtime")
        if es:
            m["thk_sync_e"] = (es[1] - t0) / MS
        if rt:
            m["thk_rt_e"] = (rt[1] - t0) / MS
    dec = first(lambda ev: ev[3] == last[3] and "graph_walk[thinker_text_decode]" in ev[2], last[1], hi)
    if dec:   # walk -> walk on the same node: prefill walk done -> the decode walk's forward on the GPU
        m["dec_walk_s"] = (dec[0] - t0) / MS
        fwd = inside(dec, "engine.forward")
        g = gpu_span(dec[3], fwd[0], fwd[1]) if fwd else None
        if g:
            m["dec_gpu_s"] = (g[0] - t0) / MS
    if len(thk0) > 1:   # split: the walk before the last one
        w = thk0[-2]
        m["prev_walk_s"], m["prev_walk_e"] = (w[0] - t0) / MS, (w[1] - t0) / MS
    rows.append(m)


def seg(r, b, e):
    return r[e] - r[b] if b in r and e in r else None


SEGS = [
    ("提问发出 → conductor 收到（API 服务：收消息、解码、预处理、分词）", "t0", "ingest_s"),
    ("conductor 登记请求、派发", "ingest_s", "ingest_e"),
    ("派发 → 编码器 walk 开始（编码器 worker 收消息、调度、准入）", "ingest_e", "enc_s"),
    ("编码器：准备输入 → GPU 开始", "enc_s", "enc_gpu_s"),
    ("编码器：GPU 计算", "enc_gpu_s", "enc_gpu_e"),
    ("① 编码 GPU 算完 → 编码器 worker 发现（event 同步）", "enc_gpu_e", "enc_sync_e"),
    ("② 编码器 worker 后处理：登记输出、路由、发送", "enc_sync_e", "enc_rt_e"),
    ("③ 发送 → Thinker worker 开始读入（跨进程消息）", "enc_rt_e", "thk_read_s"),
    ("④ Thinker worker 读入、检查就绪 → 开始调度", "thk_read_s", "thk_sched_s"),
    ("③+④ 发送 → Thinker 开始调度（同卡时 rank 0 不经跨进程读入）", "enc_rt_e", "thk_sched_s"),
    ("⑤ 调度、组批 → GPU 线程开始这一步", "thk_sched_s", "thk_walk_s"),
    ("⑥ GPU 线程：检查输入 + prepare_inputs（编码输出上 GPU、拼行）", "thk_walk_s", "prepare_e"),
    ("⑦ declare、admit、plan、preprocess", "prepare_e", "forward_s"),
    ("⑧ 发射前向 → GPU 开始", "forward_s", "thk_gpu_s"),
    ("Thinker：GPU 计算（prefill 前向）", "thk_gpu_s", "thk_gpu_e"),
    ("Thinker GPU 算完 → worker 发现、后处理", "thk_gpu_e", "thk_rt_e"),
    ("→ 客户端收到首 token", "thk_rt_e", "ttft"),
]
SEGS_FUSED = [
    ("提问发出 → conductor 收到（API 服务：收消息、解码、预处理、分词）", "t0", "ingest_s"),
    ("conductor 登记请求、派发", "ingest_s", "ingest_e"),
    ("派发 → Thinker worker 开始读入", "ingest_e", "thk_read_s"),
    ("Thinker worker 读入、检查就绪 → 开始调度", "thk_read_s", "thk_sched_s"),
    ("调度、组批 → GPU 线程开始这一步", "thk_sched_s", "thk_walk_s"),
    ("GPU 线程：检查输入 + prepare_inputs（含发射视觉编码）", "thk_walk_s", "prepare_e"),
    ("declare、admit、plan、preprocess", "prepare_e", "forward_s"),
    ("视觉编码 GPU（prepare_inputs 里发射的内核）", "prep_gpu_s", "prep_gpu_e"),
    ("编码 GPU 算完 → Thinker 前向 GPU 开始", "prep_gpu_e", "thk_gpu_s"),
    ("Thinker：GPU 计算（prefill 前向）", "thk_gpu_s", "thk_gpu_e"),
    ("Thinker GPU 算完 → worker 发现、后处理", "thk_gpu_e", "thk_rt_e"),
    ("→ 客户端收到首 token", "thk_rt_e", "ttft"),
]
for r in rows:
    r["t0"] = 0.0
fused = not any("enc_s" in r for r in rows)
segs = SEGS_FUSED if fused else SEGS
out = {"n": len(rows), "fused": fused, "segments": [], "ttft_ms": round(st.median(r["ttft"] for r in rows), 1) if rows else None}
print(f"{a.db}\n回答 {len(rows)} 次（去掉每会话前 {a.skip} 次），首 token 中位数 {out['ttft_ms']} ms，"
      f"每次 Thinker prefill walk 数 {st.median(r['n_thinker_walks'] for r in rows) if rows else '-'}")
for lab, b, e in segs:
    v = [x for x in (seg(r, b, e) for r in rows) if x is not None]
    med = round(st.median(v), 2) if v else None
    out["segments"].append({"label": lab, "from": b, "to": e, "median_ms": med, "n": len(v)})
    print(f"  {med if med is not None else '-':>8}  {lab}  (n={len(v)})")
if not fused:
    v = [seg(r, "enc_gpu_e", "thk_gpu_s") for r in rows if seg(r, "enc_gpu_e", "thk_gpu_s") is not None]
    out["handoff_gpu_idle_ms"] = round(st.median(v), 2) if v else None
    print(f"  合计 ①–⑧（编码 GPU 算完 → Thinker 前向 GPU 开始）：{out['handoff_gpu_idle_ms']}")
for lab, b, e in (("walk → walk（同一节点）：Thinker prefill GPU 算完 → decode walk 开始", "thk_gpu_e", "dec_walk_s"),
                  ("walk → walk（同一节点）：Thinker prefill GPU 算完 → decode 前向 GPU 开始", "thk_gpu_e", "dec_gpu_s")):
    v = [x for x in (seg(r, b, e) for r in rows) if x is not None]
    out[lab] = round(st.median(v), 2) if v else None
    print(f"  {out[lab] if v else '-':>8}  {lab}")
if any("prev_walk_s" in r for r in rows):
    for lab, b, e in (("指令 walk：开始 → 结束", "prev_walk_s", "prev_walk_e"), ("指令 walk 结束 → 图像 walk 开始", "prev_walk_e", "thk_walk_s")):
        v = [x for x in (seg(r, b, e) for r in rows) if x is not None]
        print(f"  {round(st.median(v), 2) if v else '-':>8}  {lab}")
        out[lab] = round(st.median(v), 2) if v else None
for k in ("plan", "admit", "declare", "preprocess", "prepare", "read_check"):
    v = [x for x in (seg(r, f"{k}_s", f"{k}_e") for r in rows) if x is not None]
    if v:
        out[f"{k}_ms"] = round(st.median(v), 2)
print("  其中：" + "，".join(f"{k} {out.get(k + '_ms')}" for k in ("read_check", "prepare", "declare", "admit", "plan", "preprocess")))
if a.json:
    json.dump({"summary": out, "turns": rows}, open(a.json, "w"), ensure_ascii=False, indent=1)
