"""Figures added on 2026-12-16 (second round): frame pacing, unified-interface comparison,
capture-bucket padding, crash fix. All numbers are passed in by build.py from result files."""
from __future__ import annotations

from svg import (GRAY, INK, LINE, MS, MUTED, PALE_GRAY, PALE_MS, PALE_VO, VO, defs, esc, line, rect, svg, text)


def pacing_svg() -> str:
    """Client pacing of bench/instr_once.py: frame i arrives at i/fps (fps 2), an answer every 1 s."""
    W, x0, x1, T = 1100, 190, 1060, 3.45
    X = lambda t: x0 + (x1 - x0) * t / T
    o = [defs()]
    rows = [("摄像头（客户端造帧）", 46), ("聊天接口 chat-sys", 104), ("realtime / 视频流", 162), ("M* C7", 220), ("预热（+W）", 278)]
    for lab, y in rows:
        o.append(text(12, y + 4, lab, 12, weight="bold"))
        o.append(line(x0, y, x1, y, LINE))
    for k in range(0, 7):
        t = k * 0.5
        o.append(line(X(t), 26, X(t), 300, "#eef1f5"))
        o.append(text(X(t), 318, f"{t:.1f} s", 10.5, "middle", MUTED))
    # camera frames
    for i in range(7):
        o.append(rect(X(i * 0.5) - 11, 36, 22, 20, PALE_GRAY, LINE, 3))
        o.append(text(X(i * 0.5), 50, f"f{i}", 10.5, "middle"))
    # chat-sys: one request per tick, carrying the frames since the last one
    for t, fr in [(1.0, "f0 f1 f2"), (2.0, "f3 f4"), (3.0, "f5 f6")]:
        o.append(rect(X(t), 92, 104, 24, PALE_VO, VO, 4))
        o.append(text(X(t) + 6, 108, f"[指令]+{fr}", 10.5))
    o.append(text(X(0.05), 128, "帧在客户端等到整秒，和指令一起发（每次重发指令）", 10.5, color=MUTED))
    # rt / vws: frames go out on arrival, trigger at the tick
    for i in range(7):
        o.append(rect(X(i * 0.5) - 5, 156, 10, 12, "#fff", INK, 2))
    for t in (1.0, 2.0, 3.0):
        o.append(f'<polygon points="{X(t)+8},{150} {X(t)+16},{162} {X(t)+8},{174} {X(t)},{162}" fill="{VO}"/>')
    o.append(text(X(1.0) + 22, 152, "◆ = response.create / video.query（紧跟整秒那一帧发出）", 10.5, color=MUTED))
    o.append(text(X(0.05), 186, "□ = 每帧到达即发（conversation.item.create / video.frame）；第一次回答带 f0–f2（视频流缓冲只留 f1 f2）", 10.5, color=MUTED))
    # C7: frames on arrival; the second frame of a pair is the trigger
    for i in range(7):
        o.append(rect(X(i * 0.5) - 5, 214, 10, 12, "#fff", INK, 2))
    for t in (0.5, 1.5, 2.5):
        o.append(f'<polygon points="{X(t)+8},{208} {X(t)+16},{220} {X(t)+8},{232} {X(t)},{220}" fill="{MS}"/>')
    o.append(text(X(0.05), 244, "服务端攒够 2 帧自动回答（凑满的那一帧就是触发；第一次是 f0 f1，回答时刻比另外两种早 0.5 s）", 10.5, color=MUTED))
    # prewarm: the older frame has 0.5 s of lead, the newer one none
    o.append(rect(X(1.5), 268, X(2.0) - X(1.5), 20, PALE_MS, MS, 3))
    o.append(text(X(1.5) + 4, 282, "f3 到：预热 [指令]+f3", 10.5))
    o.append(f'<polygon points="{X(2.0)+8},{266} {X(2.0)+16},{278} {X(2.0)+8},{290} {X(2.0)},{278}" fill="{VO}"/>')
    o.append(text(X(2.0) + 22, 282, "f4 与提问同时到：回答只新算 f4（+ 回答前缀）", 10.5))
    return svg(W, 330, "".join(o), "发帧节奏")


def ladder_svg(points, width=1000) -> str:
    """points: [(label, n, pow2_bucket, fine_bucket)] -> padded size per step under each ladder."""
    h, x0, y0, bh = 52 + 46 * len(points), 250, 40, 14
    vmax = max(p[2] for p in points)
    X = lambda v: x0 + (width - x0 - 300) * v / vmax
    o = [text(x0, 22, "一步实际回放的大小（灰 = 真实，浅色 = 补齐）", 12, color=MUTED)]
    for i, (lab0, n, p2, fine) in enumerate(points):
        y = y0 + i * 46
        o.append(text(x0 - 10, y + 18, lab0, 12, "end"))
        for k, (b, col, lab) in enumerate([(p2, VO, "上游档位（2 的幂）"), (fine, MS, "加 5 档后")]):
            yy = y + k * (bh + 3)
            o.append(rect(x0, yy, X(b) - x0, bh, col, rx=2, extra='opacity="0.35"'))
            o.append(rect(x0, yy, X(n) - x0, bh, GRAY, rx=2))
            o.append(text(X(b) + 6, yy + 11, f"{lab} → {b}（多 {b - n}，{(b - n) / n:.0%}）", 10.5))
    return svg(width, h, "".join(o), "捕获档位补齐")


def fix_svg() -> str:
    """The TP prefix-lease divergence and the fix, as two lanes per rank."""
    W = 1100
    o = [defs()]
    o.append(text(20, 22, "约 1700 token 的提示、每步 1024：分两步 prefill（chunk 1 = 0–1024，chunk 2 = 1024–1700）", 12, weight="bold"))
    lanes = [("rank 0（leader）", 60), ("rank 1（follower）", 120)]
    for lab, y in lanes:
        o.append(text(20, y + 4, lab, 12, weight="bold"))
        o.append(line(170, y, 1080, y, LINE))
    ev = [
        (180, 60, 300, "chunk 1 发出，同时租 6 页（768 token）", PALE_VO),
        (180, 120, 300, "收到租约", PALE_GRAY),
        (490, 60, 270, "chunk 1 从 0 切（量长度时 0 命中）→ 放弃", PALE_GRAY),
        (490, 120, 270, "同样放弃；算 0–1024，已提交", PALE_GRAY),
        (770, 60, 310, "chunk 2 发出：自己 chunk 1 还没提交 → 再租 6 页", PALE_VO),
        (770, 120, 310, "已存 1024 token，接不住 → TP ranks diverged", "#f7d4d4"),
    ]
    for x, y, w, s_, fill in ev:
        o.append(rect(x, y - 13, w, 26, fill, LINE, 5))
        o.append(text(x + 6, y + 4, s_, 10.5))
    o.append(rect(170, 156, 910, 40, "#eaf6f4", MS, 6))
    o.append(text(184, 181, "修复 F1（engine.decide_cached_prefix，4 行代码）：一个 walk 的前缀只在它的第 1 块决定，之后的块不再带租约。F2：量长度之前先租。", 12, color=INK))
    return svg(W, 206, "".join(o), "TP 前缀租约分叉与修复")


def bars_by_arm(rows, width=1040, label_w=300, unit="ms", vmax=None, title="", note_w=150):
    """rows: [(label, value, color, note)] horizontal bars (one per arm)."""
    bh, gap = 18, 7
    h = 30 + len(rows) * (bh + gap) + 24
    vmax = vmax or max(r[1] for r in rows if r[1] is not None) * 1.12
    X = lambda v: label_w + (width - label_w - note_w) * v / vmax
    o = [text(label_w, 18, title, 12, color=MUTED)] if title else []
    y = 30
    for lab, v, col, note in rows:
        if lab.startswith("—"):
            o.append(text(10, y + 13, lab.strip("— "), 11.5, weight="bold", color=MUTED))
            y += bh + gap
            continue
        o.append(text(label_w - 8, y + 13, lab, 11.5, "end"))
        if v is not None:
            o.append(rect(label_w, y, X(v) - label_w, bh, col, rx=3))
            o.append(text(X(v) + 6, y + 13, f"{v:.0f} {unit}" + (f"  {note}" if note else ""), 11))
        else:
            o.append(text(label_w + 6, y + 13, note or "—", 11, color=MUTED))
        y += bh + gap
    return svg(width, y + 6, "".join(o), title or "bars")
