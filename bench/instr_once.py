"""G6：指令只给一次，之后只来视频流；每次只算新到的帧，按第一次的指令回答。

每秒一个提问，只带上一次提问之后新到的帧（2 fps 即每次正好 2 帧：第 2k、2k+1 帧，第 2k+1 帧一到就提问，
第一次在 0.5 s、带 f0 f1），旧帧不参与。问题是指令的 KV 能否复用、
是原生支持还是要改代码。四种做法（--mode）：

- chat-sys   聊天接口（无状态）：[系统提示 + 指令] + [新帧]。客户端每次重发指令文本，服务端靠前缀缓存命中指令。两框架都测。
- chat-tail  对照：系统提示 + [新帧, 指令]。指令在帧之后，每次都要重算。两框架都测。
- rt         vLLM-Omni WS /v1/realtime（OpenAI Realtime 协议）：session.update 把指令存进会话（instructions），之后不再发
             任何文本。每帧一到就 conversation.item.create（一条只含这张图的 user 消息）；每秒 response.create（不带 input，
             用会话内容）；回答完 conversation.item.delete 删掉本次用过的帧与模型的回答，下次会话里只剩新到的帧。
             session.update 显式禁用 auto truncation，避免长指令触发 80% 预算阈值后丢掉唯一帧。
             （response.input 里的 item_reference 在 vLLM-Omni v0.34.0 被拒为无效事件，2026-12-02 实测。）
- vws        vLLM-Omni WS /v1/video/chat/stream：session.config 的 system_prompt = 指令，max_frames = 2（缓冲只留最近 2 帧），
             每秒发 video.query、text 为空。注意该端点把上一轮问答（文本）放在帧之前。

- msess      M* 补丁 C7 的 WS /v1/video/stream：session.config 只发一次指令，之后只发 video.frame（帧到就发）；服务端每
             攒够 2 帧自动回答一次（客户端不发任何文本或触发），回答后这批帧清空。--prewarm：未攒够时每来一帧服务端先预热
             [指令 + 已到的帧]。首 token 从发出凑满一轮的那一帧算起。

前缀命中：会话前后各取一次 /metrics（bench.adapters），记会话内的前缀查询 / 命中 token 总数。

python -m bench.instr_once --server-dir <服务目录> --mode chat-sys --instr xlong --sessions 3 --out records.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import time
from dataclasses import asdict

import websockets

from .adapters import SETTLE_S, make_adapter
from .gpu_guard import foreign_procs
from .monitor_texts import TEXTS, is_correct
from .stream import SYSTEM, Call, chat_once, frame_part, make_frame


def data_url(jpg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()


class Clock:
    def __init__(self, a=None):
        # 研究补丁（12-21）：--epoch 给所有客户端同一个绝对起点（Unix 秒），--phase-ms 给这一路加偏移，
        # 这样多路的到达相位是受控的，不取决于各进程启动的先后。不给时与原来相同。
        epoch = getattr(a, "epoch", 0.0) or 0.0
        if epoch > 0:
            self.t0 = time.perf_counter() + (epoch + getattr(a, "phase_ms", 0.0) / 1000.0 - time.time())
        else:
            self.t0 = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter() - self.t0

    async def until(self, t: float) -> None:
        await asyncio.sleep(max(0.0, t - self.now()))


def task_at(a, k: int) -> int:
    """第 k 次回答用哪个指令：--switch 的每个位置换一次，A(0) / B(1) 交替。"""
    return sum(1 for s in a.switch if s <= k) % 2


def instr_text(a, name: str, task: int) -> str:
    head = f"[session {name}] " if a.nonce else ""
    return head + SYSTEM + "\n\n" + TEXTS[a.instr][task]


def since_switch(a, k: int) -> int | None:
    past = [s for s in a.switch if s <= k]
    return k - max(past) if past else None


def frames_for(tick: float, fps: float, last_tick: float | None) -> list[int]:
    """上一次提问之后到 tick 为止新到的帧（帧 i 在 i / fps 秒到达）。"""
    lo = -1 if last_tick is None else int(last_tick * fps)
    return list(range(lo + 1, int(tick * fps) + 1))


async def run_chat(a, adapter, model, name, instr) -> list[dict]:
    clk, out, last = Clock(a), [], None
    for k, tick in enumerate(a.ticks):
        await clk.until(tick)
        ids = frames_for(tick, a.fps, last)
        last = tick
        imgs = [make_frame(name, i, a.scene_len, *a.res) for i in ids]
        parts = [frame_part(j) for j, _ in imgs]
        task = task_at(a, k)
        if a.mode == "chat-sys":
            msgs = [{"role": "system", "content": instr_text(a, name, task)}, {"role": "user", "content": parts}]
        else:
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": parts + [{"type": "text", "text": TEXTS[a.instr][task]}]}]
        body = {"model": model, "messages": msgs, "max_tokens": a.max_tokens, "stream": True,
                "modalities": ["text"], "temperature": 0.0}
        call = Call("query", clk.now(), len(ids), ids)
        late = call.t_start > tick + 0.05
        await asyncio.to_thread(chat_once, None, adapter.base, body, None, clk.t0, call)
        ttft = None if call.t_first_out is None else round((call.t_first_out - call.t_start) * 1000, 1)
        color = imgs[-1][1]
        r = asdict(call)
        r.pop("frame_ids", None)
        r.update(index=k, tick=tick, late=late, ttft_ms=ttft, expected_color=color, task=task,
                 since_switch=since_switch(a, k), correct=is_correct(task, color, call.text))
        out.append(r)
        print(f"{name} #{k:2d} t={tick:4.1f} frames {len(ids)} ttft {ttft} {'ok' if r['correct'] else 'X'} "
              f"{call.text[:20]!r} {call.error or ''}", flush=True)
    return out


async def run_msess(a, adapter, model, name, instr) -> list[dict]:
    url = adapter.base.replace("http://", "ws://") + "/v1/video/stream"
    clk, out = Clock(a), []
    n_frames = int(a.end * a.fps) + 1
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.config", "instructions": instr_text(a, name, 0),
                                  "frames_per_turn": a.per_turn, "max_tokens": a.max_tokens, "prewarm": a.prewarm,
                                  "model": model}))
        assert json.loads(await ws.recv())["type"] == "session.created"
        pending = asyncio.Queue()

        async def recv():
            async for raw in ws:
                await pending.put((clk.now(), json.loads(raw)))

        task = asyncio.create_task(recv())
        cur, k, turn_ids = None, 0, []
        for i in range(n_frames):
            await clk.until(i / a.fps)
            jpg, color = make_frame(name, i, a.scene_len, *a.res)
            t_send = clk.now()
            await ws.send(json.dumps({"type": "video.frame", "data": base64.b64encode(jpg).decode()}))
            turn_ids.append(i)
            if len(turn_ids) < a.per_turn:
                continue
            cur = {"index": k, "tick": i / a.fps, "n_frames": len(turn_ids), "t_start": t_send, "text": "",
                   "expected_color": color, "late": t_send > i / a.fps + 0.05}
            while True:   # 等这一轮回答完（下一帧要在它之后才发，与 vLLM 客户端的串行相同）
                t, m = await asyncio.wait_for(pending.get(), timeout=120)
                if m["type"] == "response.text.delta":
                    cur.setdefault("t_first", t)
                    cur["text"] += m["delta"]
                elif m["type"] == "response.done":
                    break
                elif m["type"] == "error":
                    cur["error"] = m.get("message")
                    break
            cur["ttft_ms"] = round((cur["t_first"] - cur["t_start"]) * 1000, 1) if "t_first" in cur else None
            cur["task"], cur["since_switch"] = task_at(a, k), since_switch(a, k)
            cur["correct"] = is_correct(cur["task"], color, cur["text"])
            cur.setdefault("error", None)
            out.append(cur)
            print(f"{name} #{k:2d} t={cur['tick']:4.1f} frames {len(turn_ids)} ttft {cur['ttft_ms']} "
                  f"{'ok' if cur['correct'] else 'X'} {cur['text'][:20]!r} {cur['error'] or ''}", flush=True)
            k += 1
            turn_ids = []
            if k in a.switch:   # 换指令：只发新指令，不重发帧
                await ws.send(json.dumps({"type": "session.update", "instructions": instr_text(a, name, task_at(a, k))}))
                while True:
                    _, m = await asyncio.wait_for(pending.get(), timeout=30)
                    if m["type"] in ("session.updated", "error"):
                        break
        await ws.send(json.dumps({"type": "video.done"}))
        await asyncio.sleep(0.3)
        task.cancel()
    return out


async def run_ws(a, adapter, model, name, instr) -> list[dict]:
    base = adapter.base.replace("http://", "ws://")
    url = base + ("/v1/realtime" if a.mode == "rt" else "/v1/video/chat/stream")
    if a.mode == "rt":
        url += f"?model={model}&duplex=0"
    clk, out = Clock(a), []
    async with websockets.connect(url, max_size=None) as ws:
        cur: dict = {}
        done = asyncio.Event()

        async def recv():
            async for raw in ws:
                m = json.loads(raw)
                typ = m.get("type", "")
                if not cur:
                    continue
                if typ == "response.done":   # rt：模型的回答也进了会话，记下以便删除
                    cur["out_ids"] = [o.get("id") for o in (m.get("response") or {}).get("output") or [] if o.get("id")]
                if typ == "response.created":   # rt：服务端把提示渲染好、交给引擎的时刻（诊断：发出 response.create → 此刻）
                    cur.setdefault("t_created", clk.now())
                if typ in ("response.output_text.delta", "response.text.delta") and m.get("delta"):
                    cur.setdefault("t_first", clk.now())
                    cur["text"] = cur.get("text", "") + m["delta"]
                elif typ in ("response.done", "response.text.done"):
                    done.set()
                elif typ == "error":
                    cur["error"] = json.dumps(m)[:300]
                    done.set()

        task = asyncio.create_task(recv())
        if a.mode == "rt":
            sess = {"type": "realtime", "instructions": instr_text(a, name, 0), "output_modalities": ["text"],
                    "max_output_tokens": a.max_tokens, "truncation": "disabled"}
            if a.prewarm:   # 扩展字段（vLLM-Omni 补丁 V5 / M* 补丁 C8）：图像条目一到就预热
                sess["prewarm"] = True
            if a.single_render:   # vLLM-Omni 补丁 V5：截断关闭时不做长度探测渲染
                sess["single_render"] = True
            if a.decode_on_arrival:   # vLLM-Omni 补丁 V6：图像条目一到就在线程里解码，预热与回答共用处理缓存
                sess["decode_on_arrival"] = True
            if a.slim_echo:   # vLLM-Omni 补丁 V6：回送条目时不带图片数据
                sess["slim_echo"] = True
            if a.size_cache:   # vLLM-Omni 补丁 V6：会话历史大小按条目缓存，不再每次插入都把整段历史（含图片）序列化
                sess["size_cache"] = True
            await ws.send(json.dumps({"type": "session.update", "session": sess}))
        else:
            cfg = {"type": "session.config", "model": model, "modalities": ["text"],
                   "system_prompt": instr_text(a, name, 0), "max_frames": a.per_turn, "num_frames": a.per_turn,
                   "enable_frame_filter": False, "use_audio_in_video": False,
                   "sampling_params_list": [{"temperature": 0.0, "max_tokens": a.max_tokens}]}
            if a.vws_knobs:   # vLLM-Omni 补丁 V4 / M* 补丁 C8 的会话字段；不给时 vLLM-Omni 按原生（预热开、滑动缓冲、带 2 条历史）
                cfg.update(prewarm=a.prewarm, consume_frames=a.consume, history_messages=a.history)
            await ws.send(json.dumps(cfg))
        await asyncio.sleep(0.3)
        last, sent = None, 0
        for k, tick in enumerate(a.ticks):
            if k in a.switch:   # 换指令：只发新指令，不重发帧
                text = instr_text(a, name, task_at(a, k))
                if a.mode == "rt":
                    await ws.send(json.dumps({"type": "session.update", "session": {"type": "realtime", "instructions": text}}))
                else:
                    await ws.send(json.dumps({"type": "session.update", "system_prompt": text}))
                await asyncio.sleep(0.05)
            ids = frames_for(tick, a.fps, last)
            last = tick
            imgs = {}
            for i in ids:   # 帧按到达时刻发出（两种 WS 都是）
                await clk.until(i / a.fps)
                imgs[i] = make_frame(name, i, a.scene_len, *a.res)
                if a.mode == "vws":
                    await ws.send(json.dumps({"type": "video.frame", "data": base64.b64encode(imgs[i][0]).decode(),
                                              "frame_id": str(i), "pts_ms": int(i * 1000 / a.fps)}))
                else:
                    await ws.send(json.dumps({"type": "conversation.item.create", "item": {
                        "id": f"f{i}", "type": "message", "role": "user",
                        "content": [{"type": "input_image", "image_url": data_url(imgs[i][0])}]}}))
                sent += 1
            await clk.until(tick)
            cur.clear()
            done.clear()
            cur.update(t_start=clk.now(), t_abs=time.time())
            if a.mode == "rt":
                await ws.send(json.dumps({"type": "response.create", "response": {
                    "output_modalities": ["text"], "max_output_tokens": a.max_tokens}}))
            else:
                await ws.send(json.dumps({"type": "video.query", "text": ""}))
            try:
                await asyncio.wait_for(done.wait(), timeout=120)
            except asyncio.TimeoutError:
                cur["error"] = "timeout"
            color = imgs[ids[-1]][1]
            text = cur.get("text", "")
            ttft = round((cur["t_first"] - cur["t_start"]) * 1000, 1) if "t_first" in cur else None
            created = round((cur["t_created"] - cur["t_start"]) * 1000, 1) if "t_created" in cur else None
            r = {"index": k, "tick": tick, "n_frames": len(ids), "t_start": cur["t_start"], "ttft_ms": ttft, "created_ms": created, "t_abs": cur.get("t_abs"),
                 "text": text, "error": cur.get("error"), "late": cur["t_start"] > tick + 0.05,
                 "expected_color": color, "task": task_at(a, k), "since_switch": since_switch(a, k),
                 "correct": is_correct(task_at(a, k), color, text)}
            out.append(r)
            print(f"{name} #{k:2d} t={tick:4.1f} frames {len(ids)} ttft {ttft} {'ok' if r['correct'] else 'X'} "
                  f"{text[:20]!r} {r['error'] or ''}", flush=True)
            if a.mode == "rt":   # 删掉用过的帧和回答：下次会话里只剩新帧（指令在 session 里，不受影响）
                for item_id in [f"f{i}" for i in ids] + cur.get("out_ids", []):
                    await ws.send(json.dumps({"type": "conversation.item.delete", "item_id": item_id}))
            await asyncio.sleep(0.05)
        if a.mode == "vws":
            await ws.send(json.dumps({"type": "video.done"}))
            await asyncio.sleep(0.3)
        task.cancel()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--server-dir", required=True)
    p.add_argument("--mode", choices=["chat-sys", "chat-tail", "rt", "vws", "msess"], required=True)
    p.add_argument("--instr", choices=sorted(TEXTS), default="short")
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--start", type=float, default=0.5, help="第一次提问的时刻：0.5 = 第 2 帧（f1）到达时（2026-12-17 起；之前是 1.0，第一次带 3 帧）")
    p.add_argument("--end", type=float, default=20.0)
    p.add_argument("--scene-len", type=int, default=2, help="每几帧换一次场景颜色（2 = 每秒一种，每次提问的新帧颜色都不同）")
    p.add_argument("--res", default="640x480")
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--sessions", type=int, default=1)
    p.add_argument("--session-tag", default="")
    p.add_argument("--variant", default="")
    p.add_argument("--per-turn", type=int, default=2,
                   help="每次回答用几帧（BAGEL 在 vLLM-Omni 上每个提示最多 1 张图：用 1，并配 --fps 1 --start 0 --scene-len 1）")
    p.add_argument("--prewarm", action="store_true",
                   help="msess / rt：服务端逐帧预热；vws 需同时给 --vws-knobs（不给时按原生，预热总开）")
    p.add_argument("--vws-knobs", action="store_true", help="vws：显式发送 prewarm / consume_frames / history_messages")
    p.add_argument("--consume", action="store_true", help="vws：一次提问取走缓冲里的帧（之后只用新帧）")
    p.add_argument("--history", type=int, default=2, help="vws：帧之前放几条文本历史（原生 2）")
    p.add_argument("--single-render", action="store_true", help="rt：vLLM-Omni 补丁 V5，截断关闭时只渲染一遍")
    p.add_argument("--decode-on-arrival", action="store_true", help="rt：vLLM-Omni 补丁 V6，图像条目一到就解码（同视频流）")
    p.add_argument("--slim-echo", action="store_true", help="rt：vLLM-Omni 补丁 V6，回送条目不带图片数据")
    p.add_argument("--size-cache", action="store_true", help="rt：vLLM-Omni 补丁 V6，历史大小检查用缓存的条目大小")
    p.add_argument("--arm", default="", help="记录里的臂名（默认 mode 加 +W）")
    p.add_argument("--switch", default="", help="在第几次回答前换指令（逗号分隔，A/B 交替；只发新指令、不重发帧）")
    p.add_argument("--nonce", action="store_true", help="指令前加会话名，换上的指令不会命中别的会话留下的缓存")
    p.add_argument("--model", default=None)
    p.add_argument("--epoch", type=float, default=0.0, help="多路用：所有客户端共用的起点（Unix 秒）；0 = 各自从启动时刻算")
    p.add_argument("--phase-ms", type=float, default=0.0, help="多路用：这一路相对起点推迟多少毫秒")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    a.res = tuple(int(x) for x in a.res.split("x"))
    a.switch = sorted(int(x) for x in a.switch.split(",") if x)
    step = a.per_turn / a.fps   # 每 per_turn 帧回答一次
    a.ticks = [a.start + k * step for k in range(int((a.end - a.start) / step) + 1)]
    manifest = json.load(open(os.path.join(a.server_dir, "manifest.json")))
    adapter = make_adapter(manifest, a.model)
    model = a.model or getattr(adapter, "model", None) or "qwen3_omni"
    instr = TEXTS[a.instr][0]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps({"_meta": {"args": {k: v for k, v in vars(a).items()}, "manifest": manifest,
                                      "framework": adapter.framework, "instruction": instr, "started": time.time()}}) + "\n")
        for s in range(a.sessions):
            name = f"{a.session_tag or a.mode}-{a.instr}-s{s}-{int(time.time())}"
            before = adapter.snapshot()
            run = run_chat if a.mode.startswith("chat") else run_msess if a.mode == "msess" else run_ws
            reqs = asyncio.run(run(a, adapter, model, name, instr))
            time.sleep(SETTLE_S)
            obs = adapter.observe(before, adapter.snapshot(), has_media=True)
            rec = {"session": name, "mode": a.arm or a.mode + ("+W" if a.prewarm else ""), "knobs": {
                       "vws_knobs": a.vws_knobs, "consume": a.consume, "history": a.history, "single_render": a.single_render,
                       "decode_on_arrival": a.decode_on_arrival, "slim_echo": a.slim_echo,
                       "size_cache": a.size_cache}, "instr": a.instr, "switch": a.switch, "framework": adapter.framework,
                   "variant": a.variant or adapter.framework, "requests": reqs,
                   "prefix_query_tokens": obs.prefix_query_tokens, "prefix_hit_tokens": obs.prefix_hit_tokens,
                   "requests_done": obs.requests_done, "gpu_foreign_procs": foreign_procs(manifest)}
            print(f"{name}: 前缀命中 {obs.prefix_hit_tokens}/{obs.prefix_query_tokens} token，完成 {obs.requests_done}",
                  flush=True)
            f.write(json.dumps(rec) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
