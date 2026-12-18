"""接口与图形式部分的图（第三轮重写，2026-12-17）：WebSocket 事件、各接口时序、M* 的分区 / walk、
提示怎么变成计算、每次回答的 token 条。时序图里的毫秒数由 build.py 从结果文件读出后传进来。"""
from __future__ import annotations

from svg import (GRAY, INK, LINE, MS, MUTED, PALE_GRAY, PALE_MS, PALE_VO, VO, box, defs, line, rect, sequence, svg, text, tw)

PURPLE = "#6b4fa0"


def _ms(v, fmt="{:.0f}"):
    return "?" if v is None else fmt.format(v)


# ---------------------------------------------------------------- WebSocket 是什么
def ws_event_svg() -> str:
    W = 1100
    o = [defs()]
    o.append(box(10, 40, 170, 250, "客户端", ["bench/instr_once.py", "（摄像头一侧）"], stroke=INK))
    o.append(box(W - 180, 40, 170, 250, "服务端", ["会话层：一条连接", "= 一个会话", "（指令、帧都存在这里）"], stroke=INK))
    o.append(rect(190, 46, W - 380, 22, "#eef1f5", LINE, 6))
    o.append(text(W / 2, 61, "① 先发一个 HTTP 请求“升级”成 WebSocket：ws://host:port/v1/realtime 或 /v1/video/chat/stream；之后这条连接一直开着", 11.5, "middle", MUTED))
    msgs = [
        ("→", '{"type": "session.update", "session": {"instructions": "…约 3100 token 的指令…"}}', "只发一次：指令存进会话"),
        ("→", '{"type": "conversation.item.create", "item": {"content": [{"type": "input_image", ...}]}}', "每 0.5 s：一帧"),
        ("→", '{"type": "response.create", "response": {"max_output_tokens": 8}}', "每 1 s：触发回答"),
        ("←", '{"type": "response.output_text.delta", "delta": "red"}', "服务端回的事件"),
    ]
    y = 90
    for d, js, note in msgs:
        left = d == "→"
        o.append(rect(200, y, W - 400, 40, "#fff", MS if left else VO, 6, 1.2))
        o.append(text(212, y + 17, js, 11, "start", INK))
        o.append(text(212, y + 33, note, 10.5, "start", MUTED))
        x1, x2 = (183, 197) if left else (W - 197, W - 183)
        o.append(line(*(x1, y + 20, x2, y + 20) if left else (x2, y + 20, x1 + 0, y + 20), INK, 1.4, "", "ah"))
        y += 50
    o.append(text(200, y + 8, "② 连接上双方来回发“文本消息”，每条是一个 JSON 对象；\"type\" 字段的值就是“事件类型”，其余键是这个事件的字段。", 11.5, "start", INK))
    o.append(text(200, y + 26, "所以 response.create、video.query 是“事件”（一条消息的 type），不是 URL 参数，也不是 HTTP 请求体。", 11.5, "start", INK))
    return svg(W, y + 40, "".join(o), "WebSocket 事件")


def trigger_svg(sizes) -> str:
    """“触发”发的是什么：sizes = {key: 字节数}。"""
    W = 1100
    o = [defs()]
    cols = [
        ("realtime", "response.create", '{"type": "response.create",\n "response": {"output_modalities": ["text"],\n              "max_output_tokens": 8}}',
         "没有文本、没有图：\n“按会话里现有的内容回答”", sizes.get("rt")),
        ("视频流", "video.query", '{"type": "video.query", "text": ""}',
         "text 是空串：提示里不加文字，\n回答缓冲里的帧", sizes.get("vws")),
        ("聊天接口", "一次 HTTP 请求", 'POST /v1/chat/completions\n{"messages": [system: 指令全文,\n  user: [image_url ×2（base64）]]}',
         "每次都带指令全文 + 2 帧：\n服务端不记任何东西", sizes.get("chat")),
    ]
    cw = (W - 40) / 3
    for i, (name, ev, js, note, b) in enumerate(cols):
        x = 10 + i * (cw + 10)
        col = INK if i < 2 else VO
        o.append(rect(x, 10, cw, 226, "#fff", col, 8, 1.3))
        o.append(text(x + 12, 32, name, 14, "start", col, "bold"))
        o.append(text(x + cw - 12, 32, ev, 12, "end", MUTED))
        for k, s in enumerate(js.split("\n")):
            o.append(text(x + 14, 62 + k * 17, s, 11, "start", INK))
        for k, s in enumerate(note.split("\n")):
            o.append(text(x + 14, 150 + k * 17, s, 11.5, "start", MUTED))
        if b:
            o.append(rect(x + 12, 196, cw - 24, 26, PALE_GRAY, "none", 4))
            o.append(text(x + cw / 2, 214, f"这条消息约 {b:,} 字节", 12, "middle", INK, "bold"))
    return svg(W, 246, "".join(o), "触发发的是什么")


# ---------------------------------------------------------------- 各接口时序
def seq_vo_vws(t) -> str:
    lanes = [("客户端", "bench/instr_once.py", INK), ("会话层（API 进程）", "video_stream_base.py", VO), ("引擎（Thinker）", "调度器 + 前缀 / 编码器缓存", VO)]
    m = [
        {"divider": "开始：只发一次指令"},
        {"f": 0, "t": 1, "label": 'session.config {system_prompt: 指令, max_frames: 2, prewarm, consume_frames: true, history_messages: 0}'},
        {"span": 1, "label": "存进 config.system_prompt（不算、不进引擎）", "w": 330, "rows": 1.1},
        {"divider": "t = 1.0 s：较早那帧 f2 到"},
        {"f": 0, "t": 1, "label": 'video.frame {data: "<base64 JPEG>", frame_id}'},
        {"f": 1, "t": 0, "label": "video.frame.ack（几十字节，不带图）", "color": MUTED, "dash": "4 3"},
        {"span": 1, "label": "另起线程把 JPEG 解成图（PIL），uuid = md5(原始字节)", "w": 420, "rows": 1.1, "fill": PALE_VO},
        {"f": 1, "t": 2, "label": "预热 video-warmup-*：[指令] + [f2]，max_tokens = 1", "color": VO, "lcolor": VO},
        {"span": 2, "label": "f2 编码 → 编码器缓存；KV → 前缀缓存", "w": 300, "rows": 1.1, "fill": PALE_VO},
        {"divider": "t = 1.5 s：较新那帧 f3 和提问同时到"},
        {"f": 0, "t": 1, "label": "video.frame f3，紧接着 video.query {text: \"\"}"},
        {"span": 1, "label": f"取消预热 → 等 f3 解完（{_ms(t.get('cancel->ready'))} ms）\n→ 渲染提示 + HF 处理器（{_ms(t.get('ready->built'))} ms，图已是 PIL）", "w": 400, "rows": 1.7, "fill": PALE_VO},
        {"f": 1, "t": 2, "label": f"engine.generate（video-*）；引擎前处理 + 进调度 {_ms(t.get('gen->sched'))} ms", "bold": True},
        {"span": 2, "label": f"命中 指令 + f2，只算 f3 约 {_ms(t.get('new'))} token\n调度 → 首 token {_ms(t.get('sched->first'))} ms", "w": 300, "rows": 1.7},
        {"f": 2, "t": 0, "label": "response.start → response.text.delta … → response.text.done", "color": VO, "lcolor": VO, "bold": True},
        {"span": 1, "label": "consume_frames：用过的帧移出缓冲", "w": 300, "rows": 1.1},
    ]
    return sequence(lanes, m, width=1100, step=32, title="vLLM-Omni 视频流")


def seq_vo_rt(t) -> str:
    lanes = [("客户端", "bench/instr_once.py", INK), ("会话层（API 进程）", "realtime/connection.py", VO), ("引擎（Thinker）", "调度器 + 前缀 / 编码器缓存", VO)]
    m = [
        {"divider": "开始：只发一次指令"},
        {"f": 0, "t": 1, "label": 'session.update {session: {instructions: 指令, truncation: "disabled", prewarm, single_render}}'},
        {"span": 1, "label": "存进 s.config.instructions → 回 session.updated", "w": 330, "rows": 1.1},
        {"divider": "t = 1.0 s：较早那帧 f2 到"},
        {"f": 0, "t": 1, "label": 'conversation.item.create {item: {id: "f2", content: [input_image: data URL]}}'},
        {"span": 1, "label": "只把这条消息（base64 字符串）放进 s.items，不解码", "w": 380, "rows": 1.1},
        {"f": 1, "t": 0, "label": "conversation.item.added + conversation.item.done：各带一份完整图片（约 100 KB）", "color": "#b42318", "lcolor": "#b42318", "dash": "4 3"},
        {"f": 1, "t": 2, "label": "预热 rtwarm-*：渲染 [指令] + [f2]，max_tokens = 1", "color": VO, "lcolor": VO},
        {"divider": "t = 1.5 s：较新那帧 f3 和提问同时到"},
        {"f": 0, "t": 1, "label": "conversation.item.create f3，紧接着 response.create"},
        {"span": 1, "label": f"先处理完 f3 的 item.create（回送两份图），才读到\nresponse.create：发出 → 会话层看到 {_ms(t.get('send->recv'))} ms", "w": 420, "rows": 1.7, "fill": "#fde8e7", "color": "#b42318"},
        {"span": 1, "label": f"取消预热 → _build_full_prompt 渲染整段会话（{_ms(t.get('ready->built'))} ms）\n→ 发 response.created、起回答任务（{_ms(t.get('built->gen'))} ms）", "w": 440, "rows": 1.7, "fill": PALE_VO},
        {"f": 1, "t": 2, "label": f"engine.generate（rt-resp_*）；base64 解码 + HF 处理器 + 进调度 {_ms(t.get('gen->sched'))} ms", "bold": True},
        {"span": 2, "label": f"命中 指令 + f2，只算 f3 约 {_ms(t.get('new'))} token\n调度 → 首 token {_ms(t.get('sched->first'))} ms", "w": 300, "rows": 1.7},
        {"f": 2, "t": 0, "label": "response.created → response.output_text.delta … → response.done", "color": VO, "lcolor": VO, "bold": True},
        {"f": 0, "t": 1, "label": "conversation.item.delete f2 / f3 / 回答条目（下次会话里只剩新帧）", "color": MUTED, "dash": "4 3"},
    ]
    return sequence(lanes, m, width=1100, step=32, title="vLLM-Omni realtime")


def seq_ms(t, kind="vws") -> str:
    lanes = [("客户端", "bench/instr_once.py", INK), ("会话层（Rust）", "video_session.rs", MS),
             ("data worker（Python）", "解码、模板、分词", MS), ("图引擎", "编码器节点 → Thinker 节点", MS)]
    if kind == "vws":
        cfg = 'session.config {system_prompt, max_frames: 2, prewarm, consume_frames: true}'
        frame = "video.frame f2"
        trig = "video.frame f3，紧接着 video.query"
        echo = None
        out = "response.start → response.text.delta … → response.text.done"
    else:
        cfg = 'session.update {session: {instructions, prewarm}}（/v1/realtime?duplex=0）'
        frame = "conversation.item.create f2"
        trig = "item.create f3，紧接着 response.create"
        echo = "conversation.item.added / done：只带 id，不带图"
        out = "response.created → response.output_text.delta … → response.done"
    m = [{"divider": "开始：只发一次指令"}, {"f": 0, "t": 1, "label": cfg},
         {"span": 1, "label": "存进会话（Rust 结构体）", "w": 220, "rows": 1.1},
         {"divider": "t = 1.0 s：较早那帧 f2 到"}, {"f": 0, "t": 1, "label": frame}]
    if echo:
        m.append({"f": 1, "t": 0, "label": echo, "color": MUTED, "dash": "4 3"})
    m += [
        {"f": 1, "t": 2, "label": "预热 vid/rt-warm：[指令] + [f2]，max_tokens = 1", "color": MS, "lcolor": MS},
        {"span": 2, "label": "解码 f2，记住文件；指令分词走缓存", "w": 260, "rows": 1.1, "fill": PALE_MS},
        {"f": 2, "t": 3, "label": "编码 f2 → 编码缓存；Thinker 算 f2 的 KV", "color": MS, "lcolor": MS},
        {"divider": "t = 1.5 s：较新那帧 f3 和提问同时到"},
        {"f": 0, "t": 1, "label": trig},
        {"span": 1, "label": "中止仍在跑的预热；拼 [指令] + [f2, f3]；submit", "w": 360, "rows": 1.1},
        {"f": 1, "t": 2, "label": f"收到 → 预处理完 {_ms(t.get('front'))} ms", "bold": True},
        {"span": 2, "label": "f2 命中文件记忆；只解码 f3", "w": 230, "rows": 1.1},
        {"f": 2, "t": 3, "label": "进 conductor：1 个 prefill_vision walk", "bold": True},
        {"span": 3, "label": f"编码器节点：f3 {_ms(t.get('enc'))} ms → 交接\nThinker 节点：命中 指令 + f2，算 f3（{_ms(t.get('thk'))} ms）", "w": 300, "rows": 1.7},
        {"f": 3, "t": 0, "label": out, "color": MS, "lcolor": MS, "bold": True},
    ]
    return sequence(lanes, m, width=1100, step=32, title=f"M* {kind}")


def seq_chat() -> str:
    lanes = [("客户端", "bench/instr_once.py", INK), ("API 服务", "/v1/chat/completions", MUTED), ("引擎", "前缀缓存", MUTED)]
    m = [
        {"divider": "每秒一次（第 2 帧到时）：一次独立的 HTTP 请求"},
        {"f": 0, "t": 1, "label": "POST {messages: [system: 指令全文（约 3100 token）, user: [f2, f3 的 base64]], stream: true}"},
        {"span": 1, "label": "渲染提示、分词（指令每次都重新分词）、解码 2 帧", "w": 380, "rows": 1.1},
        {"f": 1, "t": 2, "label": "生成请求", "bold": True},
        {"span": 2, "label": "前缀缓存命中指令；2 帧都现编码、现算", "w": 300, "rows": 1.1},
        {"f": 2, "t": 0, "label": "SSE：data: {choices: [{delta: \"red\"}]} …", "color": INK, "bold": True},
    ]
    return sequence(lanes, m, width=1100, step=32, title="聊天接口")


# ---------------------------------------------------------------- vLLM：视频流 vs realtime
VWS_RT_SEGS = [("send->recv", "触发送到会话层", "#8a94a6", "#fff"), ("wait", "等预热取消 / 等帧解码", "#c4cad4", INK),
               ("ready->built", "渲染提示（+ 处理图）", "#d9a441", INK), ("built->gen", "交给引擎前", "#e7bf6e", INK),
               ("gen->sched", "引擎前处理 → 进调度", "#b7862b", "#fff"), ("sched->first", "调度 → 首 token（编码 + prefill）", VO, "#fff")]


def vws_rt_svg(rows) -> str:
    """rows: [(标签, iface dict)]。"""
    from svg import stacked
    R = []
    for lab, d in rows:
        if not d:
            continue
        v = {"send->recv": d["send->recv"], "wait": round(d["recv->cancel"] + d["cancel->ready"], 1), "ready->built": d["ready->built"],
             "built->gen": d["built->gen"], "gen->sched": d["gen->sched"], "sched->first": d["sched->first"]}
        R.append((lab, {k: round(x) for k, x in v.items()}, f"{d['ttft']:.0f} ms"))
    return stacked(R, VWS_RT_SEGS, width=1100, label_w=250, title="视频流 vs realtime") if R else ""


# ---------------------------------------------------------------- M* 的图与 walk
def walk_graph_svg() -> str:
    W = 1100
    o = [defs()]
    o.append(rect(10, 10, 640, 330, "#fff", MS, 10, 1.4))
    o.append(text(24, 32, "Thinker 分区（最终版：GPU 0、1 TP2；视觉 / 音频编码器在 GPU 2）", 13, "start", MS, "bold"))
    walks = [("prefill_text", "Thinker（只有文字的提示）", False), ("prefill_audio", "audio_encoder → Thinker", False),
             ("prefill_vision  ← 本场景每次回答 1 步", "vision_encoder（视觉编码）→ Thinker（prefill，首 token 在这一步出）", True),
             ("thinker_text_decode", "Thinker（只出文字时的 decode；本场景 max_tokens 8）", True), ("thinker_decode", "Thinker → 流给 Talker（出语音时）", False)]
    y = 46
    for name, desc, on in walks:
        o.append(rect(24, y, 612, 38, PALE_MS if on else "#f6f7f9", MS if on else LINE, 6, 1.4 if on else 1))
        o.append(text(36, y + 16, name, 12, "start", MS if on else INK, "bold"))
        o.append(text(36, y + 31, desc, 11, "start", MUTED))
        y += 44
    o.append(text(24, y + 14, "提示怎么切成步（_thinker_steps）：每张图（或一组相邻的图）连同它前面的文字是一步；", 11, "start", INK))
    o.append(text(24, y + 30, "只有不带图的提示才走 prefill_text。指令是第一个 prefill_vision 步“前面的文字”，没有自己的 walk。", 11, "start", INK))
    x = 670
    for i, (title, walks2) in enumerate([("Talker 分区（GPU 2）", ["talker_prefill / last_prefill", "talker_decode"]),
                                         ("Code2Wav 分区（GPU 2）", ["code2wav_chunk（声码器）"])]):
        yy = 10 + i * 130
        o.append(rect(x, yy, 420, 116, "#fafbfc", LINE, 10))
        o.append(text(x + 14, yy + 22, title, 13, "start", MUTED, "bold"))
        for k, w in enumerate(walks2):
            o.append(rect(x + 14, yy + 34 + k * 38, 392, 30, "#f1f3f6", LINE, 6))
            o.append(text(x + 26, yy + 54 + k * 38, w, 11.5, "start", MUTED))
    o.append(text(x, 285, "只出文字时，walk_plan 对 Talker、Code2Wav 返回空：", 11.5, "start", INK))
    o.append(text(x, 302, "这两个分区不排任何 walk——图形式自然得到的“跳过”；", 11.5, "start", INK))
    o.append(text(x, 319, "vLLM-Omni 用只有 Thinker 的部署得到同样结果。", 11.5, "start", INK))
    o.append(rect(x, 330, 14, 12, PALE_MS, MS, 3))
    o.append(text(x + 20, 340, "绿色 = 本场景一次回答实际运行的 walk", 11, "start", MUTED))
    return svg(W, 352, "".join(o), "M* Qwen3-Omni 的分区与 walk")


def prompt_compute_svg(hit_ms, new_ms, hit_vo) -> str:
    """同一份提示（很长指令、预热后）在三种做法里怎么变成计算。"""
    W = 1100
    o = [defs()]
    x0, pw = 250, 820
    tot = 3768
    X = lambda t: x0 + pw * t / tot
    o.append(text(10, 24, "提示（每次回答）", 12, "start", INK, "bold"))
    o.append(rect(X(0), 10, X(3136) - X(0) - 2, 22, "#5b6675", "none", 3))
    o.append(text((X(0) + X(3136)) / 2, 26, "system + 指令 约 3136 token", 11, "middle", "#fff"))
    o.append(rect(X(3136), 10, X(3456) - X(3136) - 2, 22, "#2f8f85", "none", 3))
    o.append(text((X(3136) + X(3456)) / 2, 26, "f2", 11, "middle", "#fff"))
    o.append(rect(X(3456), 10, X(tot) - X(3456), 22, "#9fd3cc", "none", 3))
    o.append(text((X(3456) + X(tot)) / 2, 26, "f3 + 结尾", 11, "middle", INK))
    rows = [
        ("M* 最终（本场景）", "1 个 prefill_vision 步", [(0, hit_ms, "hit", f"前缀缓存命中 {hit_ms}：Thinker 节点内切掉（_skip_cached_prefix）"), (hit_ms, tot, "new", "算")],
         "指令和帧在同一个 walk 里；命中部分在 Thinker 节点上从这一步的输入里切掉，不另起 walk。"),
        ("M* 把指令拆成单独一步（第一轮试过）", "2 个步", [(0, 3136, "skip", "prefill_text 步：整段命中 → 前向整个跳过"), (3136, hit_ms, "hit", ""), (hit_ms, tot, "new", "算")],
         "能“跳过文本 walk”，但被跳的步仍要调度、两卡往返、回报：实测不预热反而慢 17 ms，没有采用。"),
        ("vLLM-Omni 最终", "调度器按 token 算", [(0, hit_vo, "hit", f"num_computed_tokens = 命中 {hit_vo}"), (hit_vo, tot, "new", "算")],
         "没有 walk 的概念：命中的 token 不排进这一步；未命中范围里的图才跑编码器。结果和 M* 一样：指令 0 计算。"),
    ]
    y = 56
    for lab, sub, segs, note in rows:
        o.append(text(10, y + 14, lab, 12, "start", INK, "bold"))
        o.append(text(10, y + 30, sub, 11, "start", MUTED))
        for a, b, kind, s in segs:
            fill = {"hit": "url(#hatch)", "skip": "#fde8e7", "new": MS if "vLLM" not in lab else VO}[kind]
            o.append(rect(X(a), y, X(b) - X(a) - 2, 26, fill, LINE if kind != "new" else "none", 3))
            if s:
                o.append(text((X(a) + X(b)) / 2, y + 17, s, 10.5, "middle", "#fff" if kind == "new" else INK))
        o.append(text(x0, y + 44, note, 11, "start", MUTED))
        y += 66
    return svg(W, y, "".join(o), "提示如何变成计算")


def token_rows_svg(rows, total=3768) -> str:
    """rows: [(标签, 命中 token, 颜色, 注)]：每次回答的提示 token，命中（斜线）与新算（色块）。"""
    W = 1100
    o = [defs()]
    x0, pw = 330, 640
    y = 8
    for lab, hit, color, note in rows:
        o.append(text(x0 - 8, y + 17, lab, 12, "end", INK))
        wh = pw * hit / total
        if hit:
            o.append(rect(x0, y, wh - 1.5, 24, "url(#hatch)", LINE, 3))
            if wh > 120:
                o.append(text(x0 + wh / 2, y + 16, f"命中 {hit}", 11, "middle", INK))
        o.append(rect(x0 + wh, y, pw - wh, 24, color, "none", 3))
        o.append(text(x0 + wh + (pw - wh) / 2, y + 16, f"新算 {total - hit}", 11, "middle", "#fff"))
        o.append(text(x0 + pw + 8, y + 16, note, 10.5, "start", MUTED))
        y += 34
    return svg(W, y + 4, "".join(o), "每次回答的 token")


def step_cost_svg(rows, series, width=1100) -> str:
    """单步 prefill 首 token：grouped。rows: 类别；series: [(名, 色, [值])]。"""
    from svg import grouped
    return grouped(rows, series, width=width, height=340, ylabel="一次不带缓存的 prefill 首 token（ms，中位数）")
