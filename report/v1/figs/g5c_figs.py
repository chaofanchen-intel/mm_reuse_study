"""G5c（帧缓冲有上限：滑动窗口 / 分段清空）图表：读 results/g5-window/5880/summary.json，生成 report/v1/chapters/g5c_figs.tex。
画图函数复用 g5_figs.py；每个数都来自 summary.json（bench.monitor_summary --json），不手工录入。

python report/v1/figs/g5c_figs.py [results/g5-window/5880/summary.json]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5_figs as g  # noqa: E402

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else g.ROOT / "results/g5-window/5880/summary.json"
OUT = g.ROOT / "report/v1/chapters/g5c_figs.tex"
rows = g.load(SRC)
VO, MS = "vllm-omni", "M* C6"


def series(load, warm):
    w = "+W" if warm else ""
    return [(f"{VO} {load}16", "head" + w, "vLLM-Omni 指令在前", "Orange", False),
            (f"{VO} {load}16", "tail" + w, "vLLM-Omni 指令在后", "Orange", True),
            (f"{MS} {load}16", "head" + w, "M* 指令在前", "Teal", False),
            (f"{MS} {load}16", "tail" + w, "M* 指令在后", "Teal", True)]


def f0(x):
    return "--" if x is None else f"{x:.0f}"


def overview(name, load, fws=((VO, "vLLM-Omni"), (MS, "M*"))):
    """每个长度一行：稳态 / 换指令那次 / 服务忙，指令在前与在后；预热与否两块。"""
    out = [f"\\newcommand{{\\{name}}}{{%", "\\begin{tabular}{llrrrrrr}", "\\toprule",
           "& & \\multicolumn{2}{c}{稳态} & \\multicolumn{2}{c}{换指令那次} & \\multicolumn{2}{c}{服务忙} \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
           "框架 / 预热 & 长度 & 在前 & 在后 & 在前 & 在后 & 在前 & 在后 \\\\", "\\midrule"]
    for fw, lab in fws:
        for warm in (False, True):
            for i in g.INSTR:
                h = rows.get((f"{fw} {load}16", i, "head" + ("+W" if warm else ""))) or {}
                t = rows.get((f"{fw} {load}16", i, "tail" + ("+W" if warm else ""))) or {}
                pct = lambda r: "--" if r.get("busy") is None else f"{r['busy'] * 100:.0f}\\%"
                first = f"{lab} / {'预热' if warm else '不预热'}" if i == "short" else ""
                out.append(f"{first} & {i} & {f0(h.get('steady'))} & {f0(t.get('steady'))} & {f0(h.get('change'))} & "
                           f"{f0(t.get('change'))} & {pct(h)} & {pct(t)} \\\\")
            out.append("\\midrule" if (fw, warm) != (fws[-1][0], True) else "\\bottomrule")
    out += ["\\end{tabular}}", ""]
    return "\n".join(out)


def compact(name, load):
    """正文用：每行 框架 × 长度；不预热 / 预热 各两组（稳态、换指令那次），指令在前 / 在后。"""
    out = [f"\\newcommand{{\\{name}}}{{%", "\\begin{tabular}{llrrrrrrrr}", "\\toprule",
           "& & \\multicolumn{4}{c}{不预热} & \\multicolumn{4}{c}{预热} \\\\",
           "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
           "& & \\multicolumn{2}{c}{稳态} & \\multicolumn{2}{c}{换指令} & \\multicolumn{2}{c}{稳态} & \\multicolumn{2}{c}{换指令} \\\\",
           "框架 & 长度 & 前 & 后 & 前 & 后 & 前 & 后 & 前 & 后 \\\\", "\\midrule"]
    for fw, lab in ((VO, "vLLM-Omni"), (MS, "M*")):
        for i in g.INSTR:
            cells = []
            for w in ("", "+W"):
                h = rows.get((f"{fw} {load}16", i, "head" + w)) or {}
                t = rows.get((f"{fw} {load}16", i, "tail" + w)) or {}
                cells += [f0(h.get("steady")), f0(t.get("steady")), f0(h.get("change")), f0(t.get("change"))]
            out.append(f"{lab if i == 'short' else ''} & {i} & " + " & ".join(cells) + " \\\\")
        out.append("\\midrule" if fw == VO else "\\bottomrule")
    out += ["\\end{tabular}}", ""]
    return "\n".join(out)


parts = ["% 由 report/v1/figs/g5c_figs.py 从 " + str(SRC.relative_to(g.ROOT)) + " 生成，勿手改", ""]
parts.append(g.bars("gsixWinQ", series("window", False), "steady", legend_cols=2, h=1.8))
parts.append(g.bars("gsixWinW", series("window", True), "steady", legend_cols=2, h=1.8))
for load, nm in (("window", "Win"), ("segment", "Seg")):
    parts.append(overview(f"gsixTable{nm}Vo", load, ((VO, "vLLM-Omni"),)))
    parts.append(overview(f"gsixTable{nm}Ms", load, ((MS, "M*"),)))
parts.append(compact("gsixSegCompact", "segment"))
OUT.write_text("\n".join(parts))
print("写入", OUT)
