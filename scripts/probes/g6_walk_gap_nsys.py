"""G6（2026-12-22）：walk → walk 的固定开销（nsys）。用指令单独 walk（MSTAR_SPLIT_LEAD_TEXT=1）的采集：
指令 walk（预热后全部命中、不跑前向）结束 → 下一个 walk（prefill_vision 的编码器节点）开始，拆成
  a  Thinker worker 后处理、报告 walk 完成（最后一个 worker.postprocess.runtime 结束）
  b  conductor 处理完成、选下一个 walk、发输入（conductor.run_loop 结束）
  c  消息到编码器 worker（其 process_new_inputs.start_read 开始）
  d  编码器 worker 读入、检查就绪、调度、准入 → 编码器 walk 开始
每段取中位数。需要先跑 g6_handoff_nsys.py 得到 handoff-warm.json（prev_walk_e、enc_s）。
用法：python scripts/probes/g6_walk_gap_nsys.py results/g6-nsys-r6/5880/ms-split
"""
import json
import sqlite3
import statistics as st
import sys

D = sys.argv[1]
con = sqlite3.connect(f"{D}/prof-warm.sqlite")
T = json.load(open(f"{D}/handoff-warm.json"))["turns"]
t0s = con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
recs = [json.loads(line) for line in open(f"{D}/records-warm.jsonl")]
qs = sorted(q["t_abs"] * 1e9 - t0s for r in recs if "_meta" not in r for q in r["requests"] if q.get("t_abs") and q.get("ttft_ms") is not None and q["index"] > 1)
ev = list(con.execute("SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)), globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start"))
encpid = next(e[3] for e in ev if "node[vision_encoder]" in e[2]) >> 24 & 0xFFFFFF
seg = {k: [] for k in ("body", "a", "b", "c", "d", "tot")}
for t, r in zip(qs, T):
    if "prev_walk_e" not in r or "enc_s" not in r:
        continue
    pe, es = t + r["prev_walk_e"] * 1e6, t + r["enc_s"] * 1e6
    sr = [e for e in ev if e[2] == "process_new_inputs.start_read" and (e[3] >> 24 & 0xFFFFFF) == encpid and pe <= e[0] < es]
    if not sr:
        continue
    rt = [e[1] for e in ev if e[2] == "worker.postprocess.runtime" and pe <= e[0] < es and e[1] < sr[-1][0]]
    if not rt:
        continue
    rt_e = max(rt)
    cl = [e[1] for e in ev if e[2] == "conductor.run_loop" and rt_e - 0.3e6 <= e[1] <= sr[-1][0]]
    if not cl:
        continue
    c_e = max(cl)
    seg["body"].append(r["prev_walk_e"] - r["prev_walk_s"])
    seg["a"].append((rt_e - pe) / 1e6)
    seg["b"].append((c_e - rt_e) / 1e6)
    seg["c"].append((sr[-1][0] - c_e) / 1e6)
    seg["d"].append((es - sr[-1][0]) / 1e6)
    seg["tot"].append((es - pe) / 1e6)
out = {k: round(st.median(v), 2) for k, v in seg.items() if v}
out["n"] = len(seg["tot"])
print(out)
json.dump(out, open(f"{D}/walkgap-warm.json", "w"), ensure_ascii=False, indent=1)
