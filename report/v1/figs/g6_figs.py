"""G6（指令只给一次、之后只推帧）图表：读 results/g6-instr-once/5880/summary.json，生成 report/v1/chapters/g6_figs.tex。
画图函数复用 g5_figs.py；每个数都来自 summary.json（bench.instr_once_summary --json），不手工录入。

python report/v1/figs/g6_figs.py [results/g6-instr-once/5880/summary.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5_figs as g  # noqa: E402

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else g.ROOT / "results/g6-instr-once/5880/summary.json"
OUT = g.ROOT / "report/v1/chapters/g6_figs.tex"
data = json.load(open(SRC))["rows"]
# g5_figs.bars 按 (变体, 长度, 位置) 取数：这里“位置”放做法（mode）
g.rows = {(r["variant"], r["instr"], r["mode"]): r for r in data}
VO, MSA, MSN = "vllm-omni", "M* C7 all", "M* C7 native"

NOWARM = [(VO, "rt", "vLLM-Omni /v1/realtime", "Orange", False),
          (MSA, "msess", "M* C7（研究改动全开）", "Teal", False),
          (MSN, "msess", "M* C7（原生）", "Teal", True)]
WARM = [(VO, "vws", "vLLM-Omni /v1/video/chat/stream", "Orange", False),
        (MSA, "msess+W", "M* C7 + 预热（研究改动全开）", "Teal", False),
        (MSN, "msess+W", "M* C7 + 预热（原生）", "Teal", True)]
RESEND = [(VO, "chat-sys", "vLLM-Omni 指令在前", "Orange", False),
          (VO, "chat-tail", "vLLM-Omni 指令在后", "Orange", True),
          ("M* all", "chat-sys", "M* 指令在前", "Teal", False),
          ("M* all", "chat-tail", "M* 指令在后", "Teal", True)]


GLAB = {"short": "约 20 token", "long": "约 800", "xlong": "约 3100"}


def f0(x):
    return "--" if x is None else f"{x:.0f}"


def table(name, keep):
    """附录：全部变体 × 做法 × 长度。"""
    lab = {"chat-sys": "聊天，指令每次重发（在前）", "chat-tail": "聊天，指令每次重发（在后）", "rt": "/v1/realtime",
           "vws": "/v1/video/chat/stream", "msess": "C7", "msess+W": "C7 + 预热"}
    out = [f"\\newcommand{{\\{name}}}{{%", "\\begin{tabular}{lllrrrr}", "\\toprule",
           "变体 & 做法 & 长度 & 稳态 & 第一个 & 每请求命中 token & 正确 \\\\", "\\midrule"]
    last = None
    for r in [r for r in data if keep(r["variant"])]:
        v = r["variant"].replace("vllm-omni", "vLLM-Omni")
        if last is not None and r["variant"] != last:
            out.append("\\midrule")
        last = r["variant"]
        out.append(f"{v} & {lab.get(r['mode'], r['mode'])} & {r['instr']} & {f0(r['steady'])} & {f0(r['first'])} & "
                   f"{f0(r['hit_per_req'])} & {r['ok']}/{r['n']} \\\\")
    out += ["\\bottomrule", "\\end{tabular}}", ""]
    return "\n".join(out)


parts = ["% 由 report/v1/figs/g6_figs.py 从 " + str(SRC.relative_to(g.ROOT)) + " 生成，勿手改", ""]
parts.append(g.bars("gsevNoWarm", glab=GLAB, series=NOWARM, key= "steady", legend_cols=1, h=1.9, ylabel="稳态首 token 中位数（ms）"))
parts.append(g.bars("gsevWarm", glab=GLAB, series=WARM, key= "steady", legend_cols=1, h=1.9, ylabel="稳态首 token 中位数（ms）"))
parts.append(g.bars("gsevResend", glab=GLAB, series=RESEND, key= "steady", legend_cols=2, h=1.9, ylabel="稳态首 token 中位数（ms）"))
parts.append(table("gsevTableVo", lambda v: v == VO))
parts.append(table("gsevTableMs", lambda v: v != VO))
OUT.write_text("\n".join(parts))
print("写入", OUT)
