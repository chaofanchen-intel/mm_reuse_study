"""常驻指令 + 视频流（G5）：第一次给出指令文本，之后只有视频帧持续到来，每隔 period 秒按“当前全部帧 + 同一条指令”
请求一次；到 change 时刻换一条新指令，之后沿用新指令。两个框架用同一个客户端、同一帧序列，走 OpenAI 聊天接口
（无状态：每个请求都带上指令文本，复用只能靠服务端的前缀缓存）。

指令文本（--instr short / long / xlong，约 20 / 700–800 / 3100 token）与两个任务见 bench/monitor_texts.py：
前 change 秒是任务 A（报最新一帧的颜色），之后换成措辞完全不同的任务 B（判冷暖）。

指令的位置（--text-pos）：
- tail：系统提示 + [帧 1..n, 指令]（Qwen 的常见写法，也是 vLLM-Omni 视频流 WS 端点的写法）。指令在新帧之后，
        KV 依赖前面的全部帧，每个请求都要重算（约 20 token）；换指令时帧的 KV 不受影响。
- head：系统提示 + [指令, 帧 1..n]。指令在前缀里，KV 从第二个请求起复用；换指令时它之后的全部帧都要重新 prefill。

--warm（W）：帧一到、两次请求之间空闲时先预热前缀（同 G3 的 W 臂，也是 vLLM-Omni WS 端点的做法）。
请求串行：上一个请求未结束时，下一个在它结束后立即发出（记 late）。与 bench/stream.py 共用 Session（帧缓冲、C4 引用）。

python -m bench.monitor --server-dir <服务目录> --text-pos head --period 1 --start 2 --change 14 --end 24 \
    --sessions 3 --out results/.../records.jsonl  [--c4]
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import asdict

from .adapters import make_adapter
from .gpu_guard import foreign_procs
from .monitor_texts import TEXTS as ALL_TEXTS, expected, is_correct
from .stream import Call, Session, c4_ref_part, frame_part, make_frame, SYSTEM

# 两个任务（A 报颜色、B 判冷暖，措辞完全不同）× 三种长度，见 bench/monitor_texts.py；--instr 选长度
TEXTS = ALL_TEXTS["short"]


class MonitorSession(Session):
    def __init__(self, args, adapter, model, name):
        super().__init__(args, adapter, model, name)
        self.text_idx = 0
        self.texts = ALL_TEXTS[args.instr]
        self.c4_text: list[int] = []      # C4：c4_done 里每个请求所用的指令（head 时指令变了，帧的 KV 不在前缀里）
        self.resets = 0                   # segment：清空次数

    def add_frame(self, i: int) -> None:
        """--load：grow 只增（到 max_frames 为止，G5b）；window 只留最近 --window 帧（每来一帧丢最老的一帧）；
        segment 攒满 --window 帧后清空，从下一帧重新开始（分段）。"""
        if self.a.load == "grow":
            return super().add_frame(i)
        self.frames[i] = make_frame(self.name, i, self.a.scene_len, *self.a.res)
        with self.lock:
            if len(self.buffer) >= self.a.window:
                if self.a.load == "window":
                    del self.buffer[0]
                else:
                    self.buffer.clear()
                    self.resets += 1
            self.buffer.append(i)
            self.version += 1
            self.lock.notify_all()

    def messages(self, ids, question, refs=False):
        frames = [c4_ref_part(self.frames[i][0]) if refs and i in self.c4_sent else frame_part(self.frames[i][0])
                  for i in ids]
        if question is None and self.a.text_pos == "head":
            question = self.texts[self.text_idx]   # 预热（W）：指令在帧之前时，预热的前缀也带指令
        text = [{"type": "text", "text": question}] if question is not None else []
        content = text + frames if self.a.text_pos == "head" else frames + text
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]

    def send(self, sess, ids, question, max_tokens, cancel, call):
        if self.c4 and self.a.text_pos == "head":
            # 指令在帧之前：上一个请求用的指令不同，则帧的 KV 不在前缀里，不能发 c4_warm（否则服务端拒绝、整包重发）
            with self.lock:
                keep = [d for d, t in zip(self.c4_done, self.c4_text) if t == self.text_idx]
                self.c4_done, self.c4_text = keep, [self.text_idx] * len(keep)
        call = super().send(sess, ids, question, max_tokens, cancel, call)
        if self.c4 and not call.cancelled and not call.error and call.status == 200:   # 基类此时把 ids 记进了 c4_done
            with self.lock:
                self.c4_text = (self.c4_text + [self.text_idx])[-2:]
        return call

    def run(self) -> dict:
        a = self.a
        self.t0 = time.perf_counter()
        stop = threading.Event()

        def frames():
            i = 0
            while not stop.is_set():
                t = i / a.fps
                if t > a.end + 1:
                    return
                time.sleep(max(0.0, t - (time.perf_counter() - self.t0)))
                self.add_frame(i)
                i += 1

        ft = threading.Thread(target=frames, daemon=True)
        ft.start()
        wt = None
        if a.warm:   # W：帧一到、服务空闲就预热（bench.stream 的 warmup_loop；请求开始时取消在途的预热）
            wt = threading.Thread(target=self.warmup_loop, daemon=True)
            wt.start()
        out = []
        k = 0
        tick = a.start
        while tick <= a.end + 1e-9:
            now = time.perf_counter() - self.t0
            late = now > tick + 0.05
            time.sleep(max(0.0, tick - now))
            self.text_idx = 1 if tick >= a.change else 0
            with self.lock:
                self.query_active = True
                if self.warm_inflight is not None:
                    self.warm_cancel.set()
                ids = list(self.buffer)
                warmed = self.warmed_version == self.version
            call = self.send(None, ids, self.texts[self.text_idx], a.max_tokens, None,
                             Call("query", time.perf_counter() - self.t0, len(ids), ids))
            with self.lock:
                self.query_active = False
                self.lock.notify_all()
            color = self.frames[ids[-1]][1] if ids else None
            r = asdict(call)
            r.pop("frame_ids", None)
            ttft = None if call.t_first_out is None else round((call.t_first_out - call.t_start) * 1000, 1)
            r.update(index=k, tick=tick, late=late, buffer_fully_warmed=warmed, text_idx=self.text_idx,
                     first_of_text=(k == 0 or tick - a.period < a.change <= tick), ttft_ms=ttft,
                     expected_color=color, expected=expected(self.text_idx, color),
                     correct=is_correct(self.text_idx, color, call.text), segment=self.resets)
            out.append(r)
            print(f"{self.name} #{k:2d} t={tick:5.1f} frames {len(ids):2d} text {self.text_idx} "
                  f"{'late ' if late else ''}ttft {ttft} {'ok' if r['correct'] else 'X'} {call.text[:24]!r} "
                  f"{call.error or ''}{' retry' if call.c4_retry else ''}", flush=True)
            k += 1
            tick += a.period
            # 串行：上一个请求超过 period 时，下一个在它结束后立即发出
            tick = max(tick, round(time.perf_counter() - self.t0, 3))
        stop.set()
        if wt:
            with self.lock:
                self.stop = True
                self.lock.notify_all()
            self.warm_cancel.set()
            wt.join()
        warm = [c for c in self.calls if c.kind == "warmup"]
        # 服务忙的时间（客户端视角）：预热与提问请求在途时长之和 / 会话时长（单路视频流占了服务多少）
        dur = lambda c: max(0.0, (c.t_done or c.t_start) - c.t_start)
        busy = sum(dur(c) for c in warm) + sum((q["t_done"] or q["t_start"]) - q["t_start"] for q in out)
        return {"session": self.name, "requests": out, "warm": a.warm, "warmup_count": len(warm),
                "warmup_cancelled": sum(c.cancelled for c in warm), "warm_busy_s": round(sum(dur(c) for c in warm), 2),
                "busy_s": round(busy, 2), "span_s": round(time.perf_counter() - self.t0, 2)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--server-dir", required=True)
    p.add_argument("--text-pos", choices=["head", "tail"], required=True)
    p.add_argument("--instr", choices=sorted(ALL_TEXTS), default="short", help="指令长度：short / long / xlong")
    p.add_argument("--period", type=float, default=1.0)
    p.add_argument("--start", type=float, default=2.0, help="第一个请求（带指令）的时刻")
    p.add_argument("--change", type=float, default=14.0, help="换指令的时刻")
    p.add_argument("--end", type=float, default=24.0)
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--max-frames", type=int, default=50)
    p.add_argument("--load", choices=["grow", "window", "segment"], default="grow",
                   help="帧缓冲：grow 只增；window 滑动窗口（留最近 --window 帧）；segment 攒满 --window 帧清空")
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--scene-len", type=int, default=6)
    p.add_argument("--res", default="640x480")
    p.add_argument("--sessions", type=int, default=1)
    p.add_argument("--session-tag", default="")
    p.add_argument("--name", default="", help="固定会话名（帧内容由会话名决定；用于两台服务逐字对照）")
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--model", default=None)
    p.add_argument("--c4", action="store_true", help="M* C4 会话模式（服务需 MSTAR_C4=1）")
    p.add_argument("--variant", default="", help="汇总时的变体名（如 C4 / C6 / one-group），空 = 框架名")
    p.add_argument("--warm", action="store_true", help="W：帧到达即预热（max_tokens=1 的前缀请求）")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    a.res = tuple(int(x) for x in a.res.split("x"))
    a.c4_hint = "latest"
    manifest = json.load(open(os.path.join(a.server_dir, "manifest.json")))
    adapter = make_adapter(manifest, a.model)
    model = a.model or getattr(adapter, "model", None) or "qwen3_omni"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps({"_meta": {"args": vars(a), "manifest": manifest, "framework": adapter.framework,
                                      "texts": ALL_TEXTS[a.instr], "started": time.time()}}) + "\n")
        for s in range(a.sessions):
            name = a.name or f"{a.session_tag or a.text_pos}-s{s}-{int(time.time())}"
            rec = MonitorSession(a, adapter, model, name).run()
            rec.update(text_pos=a.text_pos + ("+W" if a.warm else ""), instr=a.instr, load=a.load, window=a.window, framework=adapter.framework,
                       variant=a.variant or adapter.framework, c4=a.c4,
                       gpu_foreign_procs=foreign_procs(manifest))
            f.write(json.dumps(rec) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
