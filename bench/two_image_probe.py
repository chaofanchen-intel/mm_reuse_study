"""一次给两张图时，模型是否真的分别看到了两张：两张颜色不同的图，问“第一张、第二张各是什么颜色”，按顺序都答对才算对。
另记“只问最新一张”（场景六的问题）是否答对。用聊天接口（两框架都有），temperature 0。

python -m bench.two_image_probe --server-dir <服务目录> --model bagel --n 24 --out probe.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .adapters import make_adapter
from .stream import Call, chat_once, frame_part, make_frame

Q_BOTH = ("There are two images. What is the main color of the first image and of the second image? "
          "Answer with two color words in order, separated by a comma.")
Q_LAST = "What is the main color of the most recent image? Answer with one word."


def pair(k: int):
    """第 k 对：两张主色不同的图。"""
    a, ca = make_frame(f"p{k}a", 0, 1)
    j = 0
    while True:
        b, cb = make_frame(f"p{k}b{j}", 0, 1)
        if cb != ca:
            return (a, ca), (b, cb)
        j += 1


def words(text: str) -> list[str]:
    return [w.strip(".,!\"' \n").lower() for w in text.replace(",", " ").split() if w.strip(".,!\"' \n")]


def ask(adapter, model, parts, q, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": parts + [{"type": "text", "text": q}]}],
            "max_tokens": max_tokens, "stream": True, "modalities": ["text"], "temperature": 0.0}
    call = Call("query", 0.0, len(parts), list(range(len(parts))))
    chat_once(None, adapter.base, body, None, time.perf_counter(), call)
    return call


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--server-dir", required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--tag", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    manifest = json.load(open(os.path.join(a.server_dir, "manifest.json")))
    adapter = make_adapter(manifest, a.model)
    model = a.model or getattr(adapter, "model", None)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    both = last = 0
    with open(a.out, "a") as f:
        for k in range(a.n):
            (ja, ca), (jb, cb) = pair(k)
            parts = [frame_part(ja), frame_part(jb)]
            c1 = ask(adapter, model, parts, Q_BOTH, 12)
            c2 = ask(adapter, model, parts, Q_LAST, 6)
            w1, w2 = words(c1.text or ""), words(c2.text or "")
            ok_both = w1[:2] == [ca, cb]
            ok_last = bool(w2) and w2[0] == cb
            both += ok_both
            last += ok_last
            rec = {"tag": a.tag, "framework": adapter.framework, "k": k, "first": ca, "second": cb,
                   "both_text": c1.text, "last_text": c2.text, "ok_both": ok_both, "ok_last": ok_last,
                   "error": c1.error or c2.error}
            f.write(json.dumps(rec) + "\n")
            print(f"{k:2d} {ca:>6}/{cb:<6} both={c1.text!r:28} last={c2.text!r:12} {'ok' if ok_both else 'X'} "
                  f"{'ok' if ok_last else 'X'} {rec['error'] or ''}", flush=True)
    print(f"{a.tag}: 两张都答对 {both}/{a.n}，最新一张答对 {last}/{a.n}")


if __name__ == "__main__":
    main()
