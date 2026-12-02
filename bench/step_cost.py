"""单个请求的预填充代价对照：同一批“从没见过”的提示（缓存不命中）在两个框架上的首 token 时延。
文本：N 个随机词（唯一，不会命中前缀缓存）；图像：k 张唯一的噪声图 + 一句话。max_tokens=1，temperature 0，串行发送。
用来分清“Thinker 一次预填充本身”和“图像路径（编码、拼接）”各占多少，与场景无关。

python -m bench.step_cost --base http://localhost:18502 --model qwen3_omni --tag mstar --out results/g6-step-cost/5880/mstar.jsonl
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import os
import random
import time
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

WORDS = ("amber basin canyon dune ember fjord glacier harbor island jungle kelp lagoon meadow nectar orchard prairie quartz "
         "ridge summit tundra upland valley willow yarrow zenith anchor bridge candle desert engine forest garden hollow").split()


def text_of(n_words: int, seed: str) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) + str(rng.randrange(1000)) for _ in range(n_words))


def noise_jpeg(seed: str, w=640, h=480) -> bytes:
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little"))
    arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def one(base: str, body: dict) -> tuple[float, int | None, str | None]:
    u = urlsplit(base)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=300)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    t_first, prompt_tokens, err = None, None, None
    if r.status != 200:
        err = r.read()[:200].decode(errors="replace")
    else:
        while True:
            raw = r.readline()
            if not raw:
                break
            raw = raw.strip()
            if not raw.startswith(b"data:"):
                continue
            d = raw[5:].strip()
            if d == b"[DONE]":
                break
            ch = json.loads(d)
            if ch.get("usage"):
                prompt_tokens = ch["usage"].get("prompt_tokens")
            for c in ch.get("choices") or []:
                if (c.get("delta") or {}).get("content") and t_first is None:
                    t_first = time.perf_counter() - t0
    conn.close()
    return (t_first or 0) * 1000, prompt_tokens, err


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--model", default="qwen3_omni")
    p.add_argument("--tag", required=True)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cases = [("text", n) for n in (60, 150, 300, 600)] + [("image", k) for k in (1, 2)]
    run = f"{a.tag}-{int(time.time())}"
    with open(a.out, "a") as f:
        for kind, n in cases:
            for rep in range(a.reps):
                seed = f"{run}/{kind}{n}/{rep}"
                if kind == "text":
                    content = text_of(n, seed) + "\nReply with one word."
                else:
                    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(noise_jpeg(f"{seed}/{i}")).decode()}}
                               for i in range(n)] + [{"type": "text", "text": "Name the main colour in one word."}]
                body = {"model": a.model, "messages": [{"role": "user", "content": content}], "max_tokens": 1, "temperature": 0,
                        "stream": True, "stream_options": {"include_usage": True}, "modalities": ["text"]}
                ms, pt, err = one(a.base, body)
                f.write(json.dumps({"tag": a.tag, "kind": kind, "n": n, "rep": rep, "ttft_ms": round(ms, 1), "prompt_tokens": pt, "error": err}) + "\n")
                f.flush()
                time.sleep(0.2)
    print("done", a.out)


if __name__ == "__main__":
    main()
