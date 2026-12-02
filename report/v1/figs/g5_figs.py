"""G5（常驻指令 + 视频流）图表：读 results/g5-long/5880/summary.json，生成 report/v1/chapters/g5_figs.tex（TikZ 宏）。
图上的每个数都来自 summary.json（bench.monitor_summary 的 --json 输出），不手工录入。

python report/v1/figs/g5_figs.py [results/g5-long/5880/summary.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "results/g5-long/5880/summary.json"
OUT = ROOT / "report/v1/chapters/g5_figs.tex"
INSTR = ["short", "long", "xlong"]
INSTR_LAB = {"short": "短（约 20 token）", "long": "长（约 700--800）", "xlong": "很长（约 3100）"}

rows: dict = {}


def load(src: Path) -> dict:
    """读 summary.json → {(变体, 长度, 位置): 行}；也供 g5c_figs.py 复用本文件的画图函数。"""
    global rows
    rows = {(r["variant"], r["instr"], r["pos"]): r for r in json.load(open(src))["rows"]}
    return rows


def val(var, instr, pos, key):
    r = rows.get((var, instr, pos))
    return None if r is None else r.get(key)


def nice_max(v):
    for m in (100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 2500, 3000, 4000, 5000):
        if v <= m:
            return m
    return v


def ticks(ymax):
    step = {100: 25, 150: 50, 200: 50, 250: 50, 300: 100, 400: 100, 500: 100, 600: 200, 800: 200, 1000: 250,
            1200: 300, 1500: 500, 2000: 500, 2500: 500, 3000: 1000, 4000: 1000, 5000: 1000}.get(ymax, ymax // 4)
    return list(range(0, ymax + 1, step))


def bars(name, series, key, groups=INSTR, glab=INSTR_LAB, h=2.6, bw=0.36, gap=0.5, ylabel="TTFT 中位数（ms）",
         legend_cols=None):
    """分组柱状图。series：[(变体, 位置, 图例名, 颜色, 是否浅色)]；每组一个指令长度。"""
    vals = [[val(v, g, p, key) for (v, p, *_ ) in series] for g in groups]
    ymax = nice_max(max(x for row in vals for x in row if x is not None))
    sc = h / ymax
    gw = len(series) * (bw + 0.04) - 0.04
    W = len(groups) * gw + (len(groups) + 1) * gap
    out = [f"\\newcommand{{\\{name}}}{{%", "\\begin{tikzpicture}[x=1cm,y=1cm,font=\\tiny]"]
    for t in ticks(ymax):
        out.append(f"  \\draw[Line,line width=.3pt] (0,{t * sc:.3f}) -- ({W:.2f},{t * sc:.3f});"
                   f" \\node[anchor=east,text=Muted] at (-0.08,{t * sc:.3f}) {{{t}}};")
    out.append(f"  \\node[anchor=south west,text=Muted] at (-0.12,{h + 0.12:.2f}) {{{ylabel}}};")
    for gi, g in enumerate(groups):
        x0 = gap + gi * (gw + gap)
        for si, (v, p, lab, col, light) in enumerate(series):
            x = x0 + si * (bw + 0.04)
            y = vals[gi][si]
            if y is None:
                out.append(f"  \\node[anchor=south,text=Muted] at ({x + bw / 2:.3f},0) {{--}};")
                continue
            fill = f"{col}!35" if light else col
            out.append(f"  \\fill[{fill},rounded corners=.8pt] ({x:.3f},0) rectangle ++({bw},{max(y * sc, 0.02):.3f});")
            out.append(f"  \\node[anchor=south,inner sep=1pt,font=\\fontsize{{5}}{{6}}\\selectfont] at ({x + bw / 2:.3f},{y * sc:.3f}) {{{y:.0f}}};")
        out.append(f"  \\node[anchor=north,font=\\scriptsize] at ({x0 + gw / 2:.3f},-0.08) {{{glab[g]}}};")
    out.append(f"  \\draw[Muted,line width=.5pt] (0,0) -- ({W:.2f},0);")
    # 图例：一行或多行
    cols = legend_cols or len(series)
    for si, (v, p, lab, col, light) in enumerate(series):
        r, c = divmod(si, cols)
        lx, ly = c * (W / cols), -0.75 - r * 0.28
        fill = f"{col}!35" if light else col
        out.append(f"  \\fill[{fill}] ({lx:.2f},{ly:.2f}) rectangle ++(.25,.15);"
                   f" \\node[anchor=west,font=\\tiny] at ({lx + .28:.2f},{ly + .075:.2f}) {{{lab}}};")
    out += ["\\end{tikzpicture}}", ""]
    return "\n".join(out)


def lines(name, series, instr, w=6.0, h=3.0, ylabel="稳态 TTFT 中位数（ms）"):
    """稳态 TTFT 随帧数。series：[(变体, 位置, 图例名, 颜色, 虚线?)]"""
    pts = {}
    for v, p, *_ in series:
        r = rows.get((v, instr, p)) or {}
        pts[(v, p)] = sorted((int(n), y) for n, y in (r.get("steady_by_frames") or {}).items() if y is not None)
    xs = [n for s in pts.values() for n, _ in s]
    if not xs:
        return f"\\newcommand{{\\{name}}}{{(无数据)}}\n"
    xmin, xmax = min(xs), max(xs)
    ymax = nice_max(max(y for s in pts.values() for _, y in s))
    sx, sy = w / (xmax - xmin), h / ymax
    out = [f"\\newcommand{{\\{name}}}{{%", "\\begin{tikzpicture}[x=1cm,y=1cm,font=\\tiny]"]
    for t in ticks(ymax):
        out.append(f"  \\draw[Line,line width=.3pt] (0,{t * sy:.3f}) -- ({w},{t * sy:.3f});"
                   f" \\node[anchor=east,text=Muted] at (-0.08,{t * sy:.3f}) {{{t}}};")
    for n in range((xmin + 7) // 8 * 8, xmax + 1, 8):
        out.append(f"  \\draw[Muted,line width=.5pt] ({(n - xmin) * sx:.3f},0) -- ++(0,-0.06);"
                   f" \\node[anchor=north,text=Muted] at ({(n - xmin) * sx:.3f},-0.08) {{{n}}};")
    out.append(f"  \\draw[Muted,line width=.5pt] (0,0) -- ({w},0);")
    out.append(f"  \\node[anchor=north,text=Muted] at ({w / 2},-0.38) {{提问时已有的帧数}};")
    out.append(f"  \\node[anchor=south west,text=Muted] at (-0.12,{h + 0.12:.2f}) {{{ylabel}}};")
    for v, p, lab, col, dashed in series:
        s = pts[(v, p)]
        if not s:
            continue
        path = " -- ".join(f"({(n - xmin) * sx:.3f},{y * sy:.3f})" for n, y in s)
        out.append(f"  \\draw[{col},line width=1pt{',dashed' if dashed else ''}] {path};")
        n, y = s[-1]
        out.append(f"  \\node[anchor=west,font=\\tiny] at ({(n - xmin) * sx + 0.05:.3f},{y * sy:.3f}) {{{lab} {y:.0f}}};")
    out += ["\\end{tikzpicture}}", ""]
    return "\n".join(out)


VO, C4, C6, ONE, WS = "vllm-omni", "M* C4", "M* C6", "M* onegroup", "vLLM-Omni WS"
MAIN_W = [(VO, "head+W", "vLLM-Omni 指令在前", "Orange", False), (VO, "tail+W", "vLLM-Omni 指令在后", "Orange", True),
          (C6, "head+W", "M* 指令在前", "Teal", False), (C6, "tail+W", "M* 指令在后", "Teal", True),
          (WS, "tail+W", "vLLM-Omni WS 端点（在后）", "Lav", False)]
MAIN_Q = [(VO, "head", "vLLM-Omni 指令在前", "Orange", False), (VO, "tail", "vLLM-Omni 指令在后", "Orange", True),
          (C6, "head", "M* 指令在前", "Teal", False), (C6, "tail", "M* 指令在后", "Teal", True)]
WALK = [(C4, "head+W", "C4 在前", "Blue", False), (C6, "head+W", "C6 在前", "Teal", False),
        (ONE, "head+W", "全部帧一组 在前", "Lav", False),
        (C4, "tail+W", "C4 在后", "Blue", True), (C6, "tail+W", "C6 在后", "Teal", True),
        (ONE, "tail+W", "全部帧一组 在后", "Lav", True)]

def table(name, warm, vs):
    """附录：全部变体 × 长度 × 位置（warm=True 为预热轮）。"""
    lab = {VO: "vLLM-Omni", C4: "M* C4", C6: "M* C6", ONE: "M* 一组", WS: "vLLM-Omni WS"}
    out = [f"\\newcommand{{\\{name}}}{{%", "\\begin{tabular}{llrrrrr}", "\\toprule",
           "变体 & 长度 / 位置 & 第一个 & 换指令 & 稳态 & 换前 / 换后 & 正确 \\\\", "\\midrule"]
    for v in vs:
        for i in INSTR:
            for p in ("head", "tail"):
                r = rows.get((v, i, p + ("+W" if warm else "")))
                if r is None:
                    continue
                f = lambda x: "--" if x is None else f"{x:.0f}"
                out.append(f"{lab[v]} & {i} / {'前' if p == 'head' else '后'} & {f(r['first'])} & {f(r['change'])} & "
                           f"{f(r['steady'])} & {f(r['steady_pre'])} / {f(r['steady_post'])} & {r['ok']}/{r['n']} \\\\")
        out.append("\\midrule" if v != vs[-1] else "\\bottomrule")
    out += ["\\end{tabular}}", ""]
    return "\n".join(out)



def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    load(src)
    parts = ["% 由 report/v1/figs/g5_figs.py 从 " + str(src.relative_to(ROOT)) + " 生成，勿手改", ""]
    parts.append(bars("gfiveSteadyW", MAIN_W, "steady", legend_cols=3))
    parts.append(bars("gfiveChangeW", MAIN_W, "change", legend_cols=3))
    parts.append(bars("gfiveSteadyQ", MAIN_Q, "steady", legend_cols=2))
    parts.append(bars("gfiveChangeQ", MAIN_Q, "change", legend_cols=2))
    parts.append(bars("gfiveWalk", WALK, "steady", legend_cols=3, h=1.5, bw=0.3, gap=0.4))
    parts.append(lines("gfiveFramesX", [(VO, "head+W", "vLLM-Omni 在前", "Orange", False),
                                         (VO, "tail+W", "vLLM-Omni 在后", "Orange", True),
                                         (C6, "head+W", "M* 在前", "Teal", False),
                                         (C6, "tail+W", "M* 在后", "Teal", True)], "xlong", w=4.4, h=2.8))


    parts.append(table("gfiveTableWa", True, [VO, WS, C6]))
    parts.append(table("gfiveTableWb", True, [C4, ONE]))
    parts.append(table("gfiveTableQa", False, [VO, C6]))
    parts.append(table("gfiveTableQb", False, [C4, ONE]))
    OUT.write_text("\n".join(parts))
    print("写入", OUT)


if __name__ == "__main__":
    main()
