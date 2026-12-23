"""static_qa 记录的汇总：每个 (框架, 模态, history) 一行；第 0 问与第 1..K-1 问分开，各取中位数（毫秒）。

python -m bench.static_qa_summary results/speech-static/5880
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys


def load(path: str):
    meta, sessions = None, []
    for line in open(path):
        r = json.loads(line)
        if "_meta" in r:
            meta = r["_meta"]
        else:
            sessions.append(r)
    return meta, sessions


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 1) if xs else None


def summarize(root: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "*", "records-*.jsonl"))):
        if "warmup" in f:
            continue
        meta, sess = load(f)
        if not sess:
            continue
        qs = [q for s in sess for q in s["queries"]]
        hit = [q for q in qs if q["k"] >= 1]
        cold = [q for q in qs if q["k"] == 0]
        ok = [q for q in qs if q.get("correct")]
        gaps = []   # 同一回答里相邻音频块的间隔（ms）
        for q in hit:
            c = q.get("chunk_ms") or []
            gaps += [b - a for a, b in zip(c, c[1:])]
        rows.append({
            "side": sess[0].get("variant"), "state": os.path.basename(os.path.dirname(f)),
            "mods": "+".join(sess[0]["modalities"]), "history": sess[0]["history"], "n": len(hit),
            "sessions": len(sess), "wrong": len(qs) - len(ok), "errors": sum(1 for q in qs if q.get("error")),
            "q0_text": med([q.get("ms_first_text") for q in cold]), "q0_audio": med([q.get("ms_first_audio") for q in cold]),
            "text": med([q.get("ms_first_text") for q in hit]), "audio": med([q.get("ms_first_audio") for q in hit]),
            "text_done": med([q.get("ms_text_done") for q in hit]), "audio_done": med([q.get("ms_audio_done") for q in hit]),
            "audio_s": med([q.get("audio_s") for q in hit]), "chunks": med([len(q.get("chunk_ms") or []) for q in hit]),
            "chunk_gap_p50": med(gaps), "chunk_gap_max": round(max(gaps), 1) if gaps else None,
            "prefix_hit_frac": med([s["prefix_hit_tokens"] / s["prefix_query_tokens"] for s in sess
                                    if s.get("prefix_query_tokens")]),
        })
    return rows


if __name__ == "__main__":
    rows = summarize(sys.argv[1] if len(sys.argv) > 1 else "results/speech-static/5880")
    cols = ["side", "mods", "history", "n", "wrong", "errors", "q0_text", "q0_audio", "text", "audio", "text_done",
            "audio_done", "audio_s", "chunks", "chunk_gap_p50", "chunk_gap_max", "prefix_hit_frac"]
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))
