"""第三轮（2026-12-17）的图：发帧节奏（每次回答正好 2 帧）、一次回答的 GPU 时间线（nsys）。
数字都由 build.py 从结果文件读出后传进来。"""
from __future__ import annotations

from svg import (GRAY, INK, LINE, MS, MUTED, PALE_GRAY, PALE_MS, PALE_VO, VO, defs, line, rect, svg, text)


def pacing_svg() -> str:
    """bench/instr_once.py 的节奏：第 i 帧在 i×0.5 s 到；第 2k+1 帧一到就回答，每次正好 2 帧。"""
    W, x0, x1, T = 1100, 200, 1060, 3.3
    X = lambda t: x0 + (x1 - x0) * t / T
    o = [defs()]
    rows = [("摄像头（每 0.5 s 一帧）", 46), ("聊天接口", 104), ("视频流 / realtime", 162), ("预热（服务端）", 226)]
    for lab, y in rows:
        o.append(text(12, y + 4, lab, 12, weight="bold"))
        o.append(line(x0, y, x1, y, LINE))
    for k in range(0, 7):
        t = k * 0.5
        o.append(line(X(t), 26, X(t), 252, "#eef1f5"))
        o.append(text(X(t), 270, f"{t:.1f} s", 10.5, "middle", MUTED))
    for i in range(7):
        o.append(rect(X(i * 0.5) - 11, 36, 22, 20, PALE_GRAY, LINE, 3))
        o.append(text(X(i * 0.5), 50, f"f{i}", 10.5, "middle"))
    for t, fr in [(0.5, "f0 f1"), (1.5, "f2 f3"), (2.5, "f4 f5")]:
        o.append(rect(X(t), 92, 96, 24, PALE_VO, VO, 4))
        o.append(text(X(t) + 6, 108, f"[指令]+{fr}", 10.5))
    o.append(text(X(0.0), 132, "第 2 帧一到，客户端把这 2 帧和指令一起发（每次重发指令，靠前缀缓存命中）", 10.5, color=MUTED))
    for i in range(7):
        o.append(rect(X(i * 0.5) - 5, 156, 10, 12, "#fff", INK, 2))
    for t in (0.5, 1.5, 2.5):
        o.append(f'<polygon points="{X(t)+8},{150} {X(t)+16},{162} {X(t)+8},{174} {X(t)},{162}" fill="{MS}"/>')
    o.append(text(X(0.0), 192, "□ 每帧一到就发；◆ 第 2 帧发出后紧接着请求回答。指令只在会话开头发一次", 10.5, color=MUTED))
    o.append(rect(X(1.0), 216, X(1.5) - X(1.0), 20, PALE_MS, MS, 3))
    o.append(text(X(1.0) + 4, 230, "f2 到：预热 [指令]+f2", 10.5))
    o.append(f'<polygon points="{X(1.5)+8},{214} {X(1.5)+16},{226} {X(1.5)+8},{238} {X(1.5)},{226}" fill="{MS}"/>')
    o.append(text(X(1.5) + 22, 230, "f3 与提问同时到：回答时只新算 f3", 10.5))
    return svg(W, 282, "".join(o), "发帧节奏")


SEG_COLORS = {"front": ("#8a94a6", "#fff"), "enc": ("#2457a7", "#fff"), "gap": ("#d9a441", INK),
              "thk": ("#0f766e", "#fff"), "tail": ("#c9ced6", INK)}
SEG_NAMES = {"front": "提问 → GPU 开始算（前端、调度）", "enc": "视觉编码（GPU）", "gap": "编码完 → Thinker 开始（GPU 空闲）",
             "thk": "Thinker prefill + 首 token（GPU）", "tail": "其余"}


def timeline_svg(rows, width=1100, label_w=290, vmax=None, title="") -> str:
    """rows: [(标签, [(seg_key, start_ms, end_ms), ...], 右侧注)]，按时间画（不是堆叠长度），空白就是空闲。"""
    vmax = vmax or max(e for _, segs, _ in rows for _, _, e in segs) * 1.05
    x0, x1 = label_w, width - 90
    X = lambda t: x0 + (x1 - x0) * t / vmax
    top, bh, gap = 40, 26, 16
    o = [text(10, 18, title, 13, weight="bold")] if title else []
    for k in range(0, int(vmax) + 1, 20):
        o.append(line(X(k), top - 6, X(k), top + len(rows) * (bh + gap), "#eef1f5"))
        o.append(text(X(k), top + len(rows) * (bh + gap) + 14, f"{k}", 10, "middle", MUTED))
    for i, (lab, segs, note) in enumerate(rows):
        y = top + i * (bh + gap)
        o.append(text(10, y + 17, lab, 11.5))
        for key, s, e in segs:
            fill, ink = SEG_COLORS[key]
            o.append(rect(X(s), y, max(1.5, X(e) - X(s)), bh, fill, "#fff", 2))
            if X(e) - X(s) > 34:
                o.append(text((X(s) + X(e)) / 2, y + 17, f"{e - s:.0f}", 11, "middle", ink))
        o.append(text(x1 + 8, y + 17, note, 11, color=MUTED))
    ly = top + len(rows) * (bh + gap) + 34
    lx = 10
    for key in ("front", "enc", "gap", "thk"):
        fill, _ = SEG_COLORS[key]
        o.append(rect(lx, ly - 10, 14, 12, fill, "none", 2))
        o.append(text(lx + 20, ly, SEG_NAMES[key], 11))
        lx += 34 + len(SEG_NAMES[key]) * 11.5
    o.append(text(10, ly + 20, "横轴：从客户端发出提问算起的毫秒数（中位数）；条内数字为该段时长", 10.5, color=MUTED))
    return svg(width, ly + 30, "".join(o), title)


# ---------------------------------------------------------------- 第三轮补充的图（2026-12-17）
def deploy_svg() -> str:
    """三种部署：卡上放了什么。纯结构图，没有数字。"""
    from svg import box, arrow
    W = 1100
    o = [defs()]
    cols = [("M* 原生（上游配置）", MS, [("GPU 0", ["Thinker TP rank 0", "+ 视觉 / 音频编码器"], "#fff"),
                                        ("GPU 1", ["Thinker TP rank 1"], "#fff"),
                                        ("GPU 2", ["Talker / Code2Wav", "（只出文字时空闲）"], PALE_GRAY)]),
            ("M* 最终·2 卡（ranks: [0]）", "#134e4a", [("GPU 0", ["Thinker TP rank 0", "+ 视觉 / 音频编码器"], "#fff"),
                                                  ("GPU 1", ["Thinker TP rank 1"], "#fff"),
                                                  ("GPU 2", ["Talker / Code2Wav", "（只出文字时不运行）"], PALE_GRAY)]),
            ("M* 最终·3 卡（ranks: [2]）", MS, [("GPU 0", ["Thinker TP rank 0"], "#fff"),
                                              ("GPU 1", ["Thinker TP rank 1"], "#fff"),
                                              ("GPU 2", ["视觉 / 音频编码器", "+ Talker（空闲）"], PALE_MS)]),
            ("vLLM-Omni（原生 = 最终版）", VO, [("GPU 0", ["Thinker TP rank 0", "编码器在模型里（TP 切分）"], "#fff"),
                                               ("GPU 1", ["Thinker TP rank 1", "编码器在模型里（TP 切分）"], "#fff")])]
    cw = W / 4
    for ci, (title, color, gpus) in enumerate(cols):
        x0 = ci * cw + 10
        o.append(text(x0 + (cw - 20) / 2, 22, title, 13, "middle", color, "bold"))
        for gi, (g, lines, fill) in enumerate(gpus):
            y = 40 + gi * 84
            o.append(box(x0, y, cw - 20, 70, g, lines, fill=fill, stroke=color))
    o.append(text(14, 300, "M* 的编码器和 Thinker 是图上的两个节点，放哪张卡是配置里 node_groups 的一行 ranks（代码没写死）；vLLM-Omni 的编码器是 Thinker 模型的一部分，只能跟着 Thinker。", 11.5, color=MUTED))
    return svg(W, 312, "".join(o), "部署")


def prewarm_seq_svg() -> str:
    """视频流 + 预热：一次回答的消息顺序（两边协议相同）。"""
    from svg import sequence
    lanes = [("客户端", "摄像头 2 fps", INK), ("服务端前端", "接收、解码、拼提示", MUTED), ("GPU", "编码器 + Thinker", MS)]
    msgs = [
        {"divider": "t = 1.0 s：较早那帧 f2 到达"},
        {"f": 0, "t": 1, "label": "video.frame f2"},
        {"f": 1, "t": 2, "label": "预热：[指令] + f2（max_tokens=1）", "color": MS, "lcolor": MS},
        {"span": 2, "label": "编码 f2、算 KV，存进缓存\n（提问之前就做完）", "w": 260, "rows": 1.6, "fill": PALE_MS},
        {"divider": "t = 1.5 s：较新那帧 f3 和提问同时到"},
        {"f": 0, "t": 1, "label": "video.frame f3 + video.query"},
        {"f": 1, "t": 2, "label": "回答：[指令 ✓缓存] + f2 ✓缓存 + f3 新算", "bold": True},
        {"span": 2, "label": "只编码 f3、只新算约 300 个 token", "w": 260, "rows": 1.2, "fill": "#fff"},
        {"f": 2, "t": 0, "label": "首 token", "color": MS, "lcolor": MS, "bold": True},
    ]
    return sequence(lanes, msgs, width=1100, step=34, title="视频流 + 预热")


def ttft_model_svg(rows) -> str:
    """rows: [(标签, 固定, 每帧, 帧数)]：首 token = 固定 + 帧数 × 每帧。"""
    from svg import stacked
    segs = [("fixed", "固定部分（与帧数无关）", "#5b6675", "#fff"), ("f1", "现算第 1 帧", "#2f8f85", "#fff"), ("f2", "现算第 2 帧（预热能挪走的就是这一块）", "#9fd3cc", INK)]
    R = []
    for lab, fx, pf, n in rows:
        v = {"fixed": fx, "f1": pf}
        if n == 2:
            v["f2"] = pf
        R.append((lab, v, f"{fx + n * pf} ms"))
    return stacked(R, segs, width=1000, label_w=260, title="首 token = 固定 + 每帧")


def composition_svg(rows) -> str:
    """nsys 逐段：rows: [(标签, phases dict)]。"""
    from svg import stacked
    segs = [("front", "提问→GPU 开始", "#8a94a6", "#fff"), ("enc", "视觉编码", "#2457a7", "#fff"), ("gap", "交接（GPU 空闲）", "#d9a441", INK),
            ("moe", "Thinker MoE", "#0b5d57", "#fff"), ("ar", "Thinker allreduce", "#3a9c90", "#fff"), ("oth", "Thinker 其余", "#a9d6cf", INK)]
    R = []
    for lab, p in rows:
        if not p:
            continue
        oth = max(0.0, p["thk"] - p["thk_moe"] - p["thk_allreduce"])
        R.append((lab, {"front": round(p["front"]), "enc": round(p["enc"]), "gap": round(p["gap"]), "moe": round(p["thk_moe"]),
                        "ar": round(p["thk_allreduce"]), "oth": round(oth)}, f"{p['ttft']:.0f} ms"))
    return stacked(R, segs, width=1100, label_w=230, title="一次回答逐段") if R else ""


def moe_floor_svg(rows, floor) -> str:
    """rows: [(标签, MoE ms, 颜色)]；floor: 显存带宽决定的下限 ms。"""
    from svg import hbars
    R = [("下限：29 GB ÷ 960 GB/s", round(floor, 1), GRAY, "每卡读一遍全部专家权重")] + [(a, round(b, 1), c) for a, b, c in rows]
    return hbars(R, width=900, label_w=260, vmax=45, title="MoE 时间与带宽下限")


def handoff_svg(steps, est) -> str:
    """交接拆分：steps: [(名称, 现在 ms)]；est: 与 steps 一一对应的估计值（ms）。"""
    from svg import stacked
    pal = ["#b7862b", "#d9a441", "#e7bf6e", "#f0d398", "#f7e6c4"]
    segs = [(f"s{i}", n, pal[i % len(pal)], INK) for i, (n, _) in enumerate(steps)]
    now = {f"s{i}": v for i, (_, v) in enumerate(steps)}
    after = {f"s{i}": v for i, v in enumerate(est)}
    return stacked([("现在（nsys）", now, f"{sum(now.values()):.0f} ms"), ("三项改动后（估计）", after, f"约 {sum(after.values()):.0f} ms")],
                   segs, width=1100, label_w=170, title="交接拆分")


def crash_seq_svg() -> str:
    """原生 M* 分块 prefill 时两张卡前缀租约分叉。"""
    from svg import sequence
    lanes = [("Thinker rank 0", "主 rank：调度、拿租约", MS), ("Thinker rank 1", "跟随：只认租约", "#7a5195")]
    msgs = [
        {"divider": "很长指令 + 2 帧 ≈ 3700 token，每步最多 1024 → 分块 prefill"},
        {"f": 0, "t": 1, "label": "第 1 块（0 命中：长度在拿租约之前就量好了）"},
        {"span": 1, "label": "按“没有租约”算完第 1 块\n已存 1024 token", "w": 250, "rows": 1.6, "fill": "#f1ebf7"},
        {"span": 0, "label": "第 1 块还没提交（异步预取）\n又为第 2 块拿了一次租约", "w": 250, "rows": 1.6, "fill": PALE_MS},
        {"f": 0, "t": 1, "label": "第 2 块 + 租约“前 6 页用缓存”", "color": "#b42318", "lcolor": "#b42318", "bold": True},
        {"span": 1, "label": "自己已有 1024 token，接不住\n→ TP ranks diverged，服务退出", "w": 260, "rows": 1.6, "fill": "#fde8e7", "color": "#b42318"},
        {"divider": "修复：前缀只在第 1 块决定；主 rank 先拿租约再量长度"},
    ]
    return sequence(lanes, msgs, width=1000, step=34, title="崩溃机制")
