"""静态画面多问题（语音输出实验，2026-12-20）：帧只发一次，之后连问 K 个不同的问题，文本输出或文本 + 语音输出。

两个框架都走 WS /v1/video/chat/stream（vLLM-Omni 原生；M* 是补丁 C7/C8 的同协议实现，语音输出由
video_session.rs 的 stream_text_audio 转发，事件名同 vLLM-Omni：response.output_audio.delta / .done）。

一个会话：session.config → F 帧（2 fps，同一个场景，主色不变）→ 等 --settle 秒（预热跑完）→ K 个提问，
每个提问在上一个回答（文本、语音都结束）之后 --gap 秒发出。提问文字各不相同（编号），所以只有 [系统 + 帧] 是共同前缀；
history_messages=0 时提示是 [系统][帧 + 本次问题]，=2 时上一轮问答放在帧之前（vLLM-Omni 默认 2），帧的前缀每问都变。
第 0 问：这个会话的帧第一次被问（预热已做）；第 1..K-1 问：同样的帧再被问。

python -m bench.static_qa --server-dir <服务目录> --modalities text,audio --history 0 --questions 20 --sessions 3 \
    --session-tag x --out records.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import time
import wave

import websockets

from .adapters import SETTLE_S, make_adapter
from .monitor_texts import TEXTS
from .stream import SYSTEM, make_frame

BASE_Q = ["What is the main color of the images? Answer with one word.",
          "Which color dominates the picture? One word.",
          "Name the dominant color of the scene in one word.",
          "In one word, what color is the camera view?"]


def question(k: int) -> str:
    return f"Question {k + 1}. {BASE_Q[k % len(BASE_Q)]}"


async def session(a, name: str) -> dict:
    t0 = time.perf_counter()
    rel = lambda: time.perf_counter() - t0
    audio = "audio" in a.modalities
    stages = [{"temperature": 0.0, "max_tokens": a.max_tokens}]
    if audio:
        stages += [{"max_tokens": a.talker_max_tokens, "temperature": 0.0, "top_k": 1, "seed": 42}, {}]
    cfg = {"type": "session.config", "model": a.model, "modalities": a.modalities, "system_prompt": TEXTS[a.instr][0] if a.instr != "short-sys" else SYSTEM,
           "max_frames": a.max_frames, "num_frames": min(128, a.max_frames), "enable_frame_filter": False,
           "use_audio_in_video": False, "sampling_params_list": stages, "prewarm": a.prewarm,
           "consume_frames": False, "history_messages": a.history}
    need = {"text"} | ({"audio"} if audio else set())
    out: list[dict] = []
    async with websockets.connect(a.url, max_size=None, ping_interval=None) as ws:
        await ws.send(json.dumps(cfg))
        cur: dict | None = None
        done = asyncio.Event()

        async def receiver():
            async for raw in ws:
                m = json.loads(raw)
                t, typ = rel(), m.get("type")
                if cur is None:
                    continue
                if typ == "response.text.delta" and m.get("delta"):
                    cur.setdefault("t_first_text", t)
                    cur["text"] = cur.get("text", "") + m["delta"]
                elif typ == "response.output_audio.delta":
                    cur.setdefault("t_first_audio", t)
                    cur.setdefault("chunk_t", []).append(t)
                    try:
                        with wave.open(io.BytesIO(base64.b64decode(m.get("data", ""))), "rb") as w:
                            cur["audio_samples"] = cur.get("audio_samples", 0) + w.getnframes()
                            cur["audio_rate"] = w.getframerate()
                    except Exception as e:   # noqa: BLE001
                        cur["audio_parse_error"] = str(e)[:100]
                elif typ == "response.text.done":
                    cur["t_text_done"] = t
                    cur.setdefault("text", m.get("text", ""))
                    cur["done"] = cur.get("done", set()) | {"text"}
                elif typ == "response.output_audio.done":
                    cur["t_audio_done"] = t
                    cur["done"] = cur.get("done", set()) | {"audio"}
                elif typ == "error":
                    cur["error"] = m.get("message")
                    cur["done"] = need
                if cur.get("done", set()) >= need:
                    done.set()

        recv = asyncio.create_task(receiver())
        color = None
        for i in range(a.frames):
            await asyncio.sleep(max(0.0, i / a.fps - rel()))
            jpg, color = make_frame(name, i, 10**6, *a.res)   # scene_len 极大：整段同一个场景
            await ws.send(json.dumps({"type": "video.frame", "data": base64.b64encode(jpg).decode(),
                                      "frame_id": str(i), "pts_ms": int(i * 1000 / a.fps)}))
        await asyncio.sleep(a.settle)
        for k in range(a.questions):
            cur = {"k": k, "t_query": rel()}
            done.clear()
            await ws.send(json.dumps({"type": "video.query", "text": question(k)}))
            try:
                await asyncio.wait_for(done.wait(), timeout=300)
            except asyncio.TimeoutError:
                cur["error"] = "timeout"
            c = cur
            c["done"] = sorted(c.get("done", set()))
            c["correct"] = bool(color and color in c.get("text", "").lower())
            c["expected"] = color
            for key in ("t_first_text", "t_first_audio", "t_text_done", "t_audio_done"):
                if key in c:
                    c[key.replace("t_", "ms_", 1)] = round((c[key] - c["t_query"]) * 1000, 1)
            if "chunk_t" in c:
                c["chunk_ms"] = [round((x - c["t_query"]) * 1000, 1) for x in c.pop("chunk_t")]
            if c.get("audio_samples"):
                c["audio_s"] = round(c["audio_samples"] / c.get("audio_rate", 24000), 3)
            for key in [k_ for k_ in c if k_.startswith("t_")]:
                c.pop(key)
            out.append(c)
            cur = None
            await asyncio.sleep(a.gap)
        await ws.send(json.dumps({"type": "video.done"}))
        await asyncio.sleep(0.3)
        recv.cancel()
    return {"session": name, "frames": a.frames, "queries": out}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--server-dir", required=True)
    p.add_argument("--modalities", default="text")
    p.add_argument("--history", type=int, default=0, help="帧之前放几条文本历史（vLLM-Omni 原生 2）")
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--questions", type=int, default=20)
    p.add_argument("--gap", type=float, default=1.0, help="上一个回答结束到下一个提问的间隔（秒）")
    p.add_argument("--settle", type=float, default=2.0, help="最后一帧到第一个提问的间隔（预热跑完）")
    p.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--instr", default="short-sys", help="系统指令：short-sys（默认，一句话）或 bench.monitor_texts 的 short / long / xlong（第一条）")
    p.add_argument("--max-frames", type=int, default=50)
    p.add_argument("--res", default="640x480")
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--talker-max-tokens", type=int, default=512)
    p.add_argument("--sessions", type=int, default=3)
    p.add_argument("--session-tag", default="sq")
    p.add_argument("--variant", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    a.modalities = a.modalities.split(",")
    a.res = tuple(int(x) for x in a.res.split("x"))
    manifest = json.load(open(os.path.join(a.server_dir, "manifest.json")))
    a.url = manifest["base_url"].replace("http://", "ws://") + "/v1/video/chat/stream"
    cmd = manifest.get("command", [])
    a.model = cmd[cmd.index("--served-name") + 1] if "--served-name" in cmd else (
        cmd[cmd.index("--served-model-name") + 1] if "--served-model-name" in cmd else None)
    ad = make_adapter(manifest, a.model)
    with open(a.out, "a") as f:
        f.write(json.dumps({"_meta": {"args": {k: v for k, v in vars(a).items()}, "manifest": manifest,
                                      "started": time.time()}}) + "\n")
        for s in range(a.sessions):
            name = f"{a.session_tag}-s{s}-{int(time.time())}"
            try:
                before = ad.snapshot()
            except Exception:   # noqa: BLE001
                before = None
            rec = asyncio.run(session(a, name))
            if before is not None:
                time.sleep(SETTLE_S)
                try:
                    obs = ad.observe(before, ad.snapshot(), has_media=True)
                    rec["prefix_query_tokens"], rec["prefix_hit_tokens"] = obs.prefix_query_tokens, obs.prefix_hit_tokens
                    rec["encoder_calls"] = obs.encoder_calls
                except Exception as e:   # noqa: BLE001
                    rec["observe_error"] = str(e)[:120]
            rec.update(modalities=a.modalities, history=a.history, variant=a.variant, prewarm=a.prewarm)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            for q in rec["queries"][:3] + rec["queries"][-1:]:
                print(f"{name} q{q['k']:2d} first_text {q.get('ms_first_text')} first_audio {q.get('ms_first_audio')} "
                      f"audio_s {q.get('audio_s')} {'ok' if q['correct'] else 'X'} {q.get('text', '')[:30]!r} "
                      f"{q.get('error') or ''}", flush=True)


if __name__ == "__main__":
    main()
