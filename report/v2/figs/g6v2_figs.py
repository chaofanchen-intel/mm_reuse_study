"""v2 图表：读 results/g6-v2/5880/summary.json（bench.instr_once_summary --json，合并 v2 的全部记录），生成 report/v2/chapters/figs.tex。
画图函数借用 report/v1/figs/g5_figs.py 的 bars；每个数都来自 summary.json，不手工录入。

python report/v2/figs/g6v2_figs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "report/v1/figs"))
import g5_figs as g  # noqa: E402

SRC = ROOT / "results/g6-v2/5880/summary.json"
OUT = ROOT / "report/v2/chapters/figs.tex"
data = json.load(open(SRC))["rows"]
for r in data:
    r["acc"] = 100.0 * r["ok"] / r["n"] if r.get("n") else None
by_vmi = {(r["variant"], r["instr"], r["mode"]): r for r in data}
GLAB = {"short": "指令 20 token", "long": "800", "xlong": "3100"}
VO, V2, NAT = "vllm-omni", "M* v2", "M* C7 native"
ABL = [("M* C7 a0", "C7"), ("M* C7 a", "+K1"), ("M* C7 b", "+M1"), ("M* C7 c", "+M3/4"),
       ("M* C7 d", "+C1/C2"), (V2, "v2")]
BVO, BMS, BMS2 = "vllm-omni BAGEL", "M* BAGEL", "M* BAGEL 2 帧"


def f0(x):
    return "--" if x is None else f"{x:.0f}"


def bars_vmi(name, series, key_override=None, **kw):
    g.rows = by_vmi
    key = key_override or "steady"
    if all(by_vmi.get((v, i, m), {}).get(key) is None for v, m, *_ in series for i in GLAB):
        return f"\\newcommand{{\\{name}}}{{(无数据)}}\n"
    return g.bars(name, series=series, key=key, glab=GLAB, **kw)


def ablation(name, instr):
    """横轴是逐项叠加的变体，每组两根：不预热 / 预热（指令 instr）。"""
    g.rows = {(r["mode"], r["variant"], r["instr"]): r for r in data}
    series = [("msess", instr, "不预热", "Teal", False), ("msess+W", instr, "帧到达即预热", "Teal", True)]
    lab = dict(ABL)
    return g.bars(name, series=series, key="steady", groups=[v for v, _ in ABL], glab=lab, h=1.9, bw=0.3, gap=0.45,
                  ylabel="稳态首 token 中位数（ms）")


def ref_lines(name, instr):
    """消融图旁的 vLLM-Omni 参照数（文字）。"""
    rt = by_vmi.get((VO, instr, "rt"), {}).get("steady")
    ws = by_vmi.get((VO, instr, "vws"), {}).get("steady")
    return f"\\newcommand{{\\{name}}}{{vLLM-Omni：/v1/realtime {f0(rt)}，/v1/video/chat/stream {f0(ws)}}}\n"


def table(name, keep, lab):
    out = [f"\\newcommand{{\\{name}}}{{%", "\\begin{tabular}{lllrrrr}", "\\toprule",
           "变体 & 做法 & 指令 & 稳态 & 第一个 & 每请求命中 token & 正确 \\\\", "\\midrule"]
    last = None
    for r in [r for r in data if keep(r)]:
        if last is not None and r["variant"] != last:
            out.append("\\midrule")
        last = r["variant"]
        v = r["variant"].replace("vllm-omni", "vLLM-Omni")
        out.append(f"{v} & {lab.get(r['mode'], r['mode'])} & {r['instr']} & {f0(r['steady'])} & {f0(r['first'])} & "
                   f"{f0(r['hit_per_req'])} & {r['ok']}/{r['n']} \\\\")
    out += ["\\bottomrule", "\\end{tabular}}", ""]
    return "\n".join(out)


MODE_LAB = {"chat-sys": "聊天（指令每次重发）", "chat-tail": "聊天（指令在帧后）", "rt": "/v1/realtime", "vws": "/v1/video/chat/stream",
            "msess": "C7", "msess+W": "C7 + 预热"}
parts = [f"% 由 report/v2/figs/g6v2_figs.py 从 {SRC.relative_to(ROOT)} 生成，勿手改", ""]
parts.append(bars_vmi("qwNoWarm", [(VO, "rt", "vLLM-Omni /v1/realtime", "Orange", False),
                                   (V2, "msess", "M* v2（C7）", "Teal", False),
                                   (NAT, "msess", "M* 原生 + 只加 C7（1024 预算）", "Teal", True)],
                      legend_cols=1, h=1.9, ylabel="稳态首 token 中位数（ms）"))
parts.append(bars_vmi("qwWarm", [(VO, "vws", "vLLM-Omni /v1/video/chat/stream", "Orange", False),
                                 (V2, "msess+W", "M* v2（C7 + 预热）", "Teal", False),
                                 (NAT, "msess+W", "M* 原生 + 只加 C7（1024 预算）", "Teal", True)],
                      legend_cols=1, h=1.9, ylabel="稳态首 token 中位数（ms）"))
parts.append(ablation("ablXlong", "xlong"))
parts.append(ref_lines("ablRefXlong", "xlong"))
parts.append(bars_vmi("bagelOne", [(BVO, "rt", "vLLM-Omni /v1/realtime", "Orange", False),
                                   (BVO, "vws", "vLLM-Omni /v1/video/chat/stream", "Lav", False),
                                   (BMS, "msess", "M* 会话接口", "Teal", False),
                                   (BVO, "chat-sys", "vLLM-Omni 聊天（指令每次重发）", "Orange", True),
                                   (BMS, "chat-sys", "M* 聊天（指令每次重发）", "Teal", True)],
                      legend_cols=2, h=1.9, ylabel="稳态首 token 中位数（ms）"))
BVO2 = "vllm-omni BAGEL 2 帧（V2）"
parts.append(bars_vmi("bagelTwo", [(BVO2, "rt", "vLLM-Omni + V2 /v1/realtime", "Orange", False),
                                   (BVO2, "chat-sys", "vLLM-Omni + V2 聊天（指令每次重发）", "Orange", True),
                                   (BMS2, "msess", "M* 会话接口", "Teal", False),
                                   (BMS2, "msess+W", "M* 会话接口 + 预热", "Teal", True)],
                      legend_cols=2, h=1.9, ylabel="稳态首 token 中位数（ms）"))
parts.append(bars_vmi("bagelTwoAcc", [(BVO2, "rt", "vLLM-Omni + V2 /v1/realtime", "Orange", False),
                                      (BVO2, "chat-sys", "vLLM-Omni + V2 聊天", "Orange", True),
                                      (BVO2, "vws", "vLLM-Omni + V2 视频流接口", "Lav", False),
                                      (BMS2, "msess", "M* 会话接口（预热同为 100\\%）", "Teal", False)],
                      legend_cols=2, h=1.9, ylabel="最新一帧答对的比例（\\%）", key_override="acc"))
parts.append(table("tabQwen", lambda r: not r["variant"].startswith(("M* C7 a", "M* C7 b", "M* C7 c", "M* C7 d"))
                   and "BAGEL" not in r["variant"], MODE_LAB))
parts.append(table("tabAbl", lambda r: r["variant"].startswith(("M* C7 a", "M* C7 b", "M* C7 c", "M* C7 d")), MODE_LAB))
parts.append(table("tabBagel", lambda r: "BAGEL" in r["variant"], MODE_LAB))
OUT.write_text("\n".join(parts))
print("写入", OUT)
