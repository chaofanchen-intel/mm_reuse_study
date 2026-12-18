"""第 7 节：统一接口对比（2026-12-16 第二轮）。build.py 调用 html()。"""
from __future__ import annotations

import os

UNI_DIRS = {"ms": "results/g6-v2-unified/5880/mstar-ms/records.jsonl",
            "ms2": "results/g6-v2-unified/5880/mstar-ms2/records.jsonl",
            "vo": "results/g6-v2-unified/5880/vllm-omni-vo/records.jsonl",
            "vot": "results/g6-v2-unified/5880/vllm-omni-vot/records.jsonl"}


def load(root, summarize):
    U = {}
    for k, p in UNI_DIRS.items():
        if os.path.exists(os.path.join(root, p)):
            for key, v in summarize(p).items():
                U[key] = v
    return U


def val(U, variant, mode, instr):
    r = U.get((variant, mode, instr))
    return r["steady"] if r and r["steady"] is not None and r["s"] >= 3 else None


def cell(U, variant, mode, instr):
    r = U.get((variant, mode, instr))
    if not r or r["steady"] is None:
        return "<span class='small'>待测</span>"
    extra = "" if r["ok"] == r["n"] else f"<br><span class='small'>答对 {r['ok']}/{r['n']}</span>"
    part = "" if r["s"] >= 3 else f"<br><span class='small'>{r['s']} 会话</span>"
    return f"{r['steady']}{extra}{part}"
