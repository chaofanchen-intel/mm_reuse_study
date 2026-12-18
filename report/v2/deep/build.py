"""G6 第三轮报告（HTML，单文件，内嵌 SVG）：两边只分“原生”和“最终版”，数据全部 2026-12-17 重测。

python report/v2/deep/build.py  →  report/v2/deep/g6_deep_dive.html

数字全部从结果文件读取（路径见 SRC），缺数据的格子写“待测”。第二轮的生成脚本与页面归档在 old/。
"""
from __future__ import annotations

import glob
import json
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, HERE)
import svg as S  # noqa: E402
from svg import MS, VO, MUTED, INK  # noqa: E402
import figs_final as F  # noqa: E402

M = "5880"
SRC = {
    "single": f"results/g6-final/{M}",
    "multi": f"results/g6-final-multi/{M}",
    "switch": f"results/g6-final-switch/{M}",
    "nsys": f"results/g6-nsys/{M}",
    "nsys_final": f"results/g6-nsys-final/{M}",
    "ab": f"results/g6-ab/{M}",
    "handoff": f"results/g6-handoff/{M}",
    "arbench": f"results/g6-ar-bench/{M}/ar_bench.json",
    "nsys_short": f"results/g6-nsys-short/{M}",
    "nsys_r4": f"results/g6-nsys-handoff-xlong/{M}",
}
MS_PALE, VO_PALE = "#7fb8b1", "#e59a6c"
INSTRS = ("short", "long", "xlong")
INSTR_LAB = {"short": "短指令（约 20 token）", "long": "长指令（约 800 token）", "xlong": "很长指令（约 3100 token）"}


def P(*a):
    return os.path.join(ROOT, *a)


# ------------------------------------------------------------------ 数据
def summarize(paths):
    """每会话去掉第一次回答（冷启动），其余首 token 合在一起取中位数。key = (variant, mode, instr)。"""
    g = {}
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if "_meta" in r:
                continue
            d = g.setdefault((r.get("variant", ""), r["mode"], r["instr"]),
                             {"t": [], "ok": 0, "n": 0, "s": 0, "fail": 0, "late": 0, "err": []})
            good = [q for q in r["requests"] if not q.get("error") and q.get("ttft_ms") is not None]
            d["t"] += [q["ttft_ms"] for q in good if q["index"] > 0]
            d["ok"] += sum(int(q["correct"]) for q in good)
            d["n"] += len(r["requests"])
            d["late"] += sum(int(bool(q.get("late"))) for q in r["requests"])
            d["s"] += 1
            bad = [q.get("error") for q in r["requests"] if q.get("error")]
            d["fail"] += int(bool(bad))
            d["err"] += bad[:1]
    return {k: {"steady": round(st.median(v["t"])) if v["t"] else None, "p90": round(sorted(v["t"])[int(len(v["t"]) * 0.9)]) if v["t"] else None,
                "ok": v["ok"], "n": v["n"], "s": v["s"], "fail": v["fail"], "late": v["late"], "err": v["err"]}
            for k, v in g.items()}


U = summarize(sorted(glob.glob(P(SRC["single"], "*", "records.jsonl"))))
AB = summarize(sorted(glob.glob(P(SRC["ab"], "*", "records.jsonl"))))
MU = summarize(sorted(glob.glob(P(SRC["multi"], "*", "records-c*.jsonl"))))
HO = summarize(sorted(glob.glob(P(SRC["handoff"], "*", "records.jsonl"))))


def u(variant, mode, instr="xlong", D=None):
    r = (D or U).get((variant, mode, instr))
    return r["steady"] if r else None


def cell(variant, mode, instr="xlong", D=None, bold=False):
    r = (D or U).get((variant, mode, instr))
    if not r:
        return "<span class='small'>待测</span>"
    if r["steady"] is None:
        return f"<span class='tag t-no'>崩溃</span><div class='small'>{r['fail']}/{r['s']} 会话出错</div>"
    v = f"<b>{r['steady']}</b>" if bold else f"{r['steady']}"
    bad = f" <span class='tag t-no'>{r['fail']} 会话出错</span>" if r["fail"] else ""
    wrong = f"<div class='small'>答对 {r['ok']}/{r['n']}</div>" if r["ok"] < r["n"] else ""
    return v + bad + wrong


def nanswers(D=None, pred=lambda k: True):
    D = D or U
    return sum(v["n"] for k, v in D.items() if pred(k))


def load_json(path):
    p = P(path)
    return json.load(open(p)) if os.path.exists(p) else {}


PH = load_json(f"{SRC['nsys']}/phases.json")
PHF = load_json(f"{SRC['nsys_final']}/phases.json")


def ph(name, warm=True, final=False):
    D = PHF if final else PH
    key = f"{SRC['nsys_final' if final else 'nsys']}/{name}/turns-{'warm' if warm else 'nowarm'}.json"
    return D.get(key)


def pp_stats(path):
    """M* data worker 计时（MSTAR_PREPROCESS_LOG）：每次回答的读图、提示处理、分词、图像处理器（中位数 ms）。"""
    p = P(path)
    if not os.path.exists(p):
        return {}
    L = open(p).read().splitlines()
    out = {}
    turn = [l for l in L if "prepare_input" in l and "vidturn" in l]
    for k in ("load_media_ms", "process_prompt_ms", "layout_keys_ms"):
        v = [float(re.search(k + r"=([\d.]+)", l).group(1)) for l in turn]
        if v:
            out[k] = round(st.median(v), 1)
    tok = [float(re.search(r"ms=([\d.]+)", l).group(1)) for l in L if l.split("\t")[1].startswith("tokenize tokens=3")]
    if tok:
        out["tokenize_xlong_ms"] = round(st.median(tok), 2)
    img = [float(re.search(r"image_loop_ms=([\d.]+)", l).group(1)) for l in L if "process_prompt images=2 hits=1" in l]
    if img:
        out["image_loop_ms"] = round(st.median(img), 1)
    out["n"] = len(turn)
    return out


PP_FINAL = pp_stats(f"{SRC['single']}/ms-final/server-preprocess.log")
PP_AB = pp_stats(f"{SRC['ab']}/ms-final/server-preprocess.log")   # 分词缓存之前


def switch_rows():
    import subprocess
    files = sorted(glob.glob(P(SRC["switch"], "*", "records.jsonl")))
    if not files:
        return []
    out = P(SRC["switch"], "summary.json")
    subprocess.run([sys.executable, "-m", "bench.switch_summary", *files, "--json", out], cwd=ROOT, capture_output=True)
    return json.load(open(out)) if os.path.exists(out) else []


SW = switch_rows()


def swr(variant, mode, instr="xlong"):
    for r in SW:
        if r["variant"] == variant and r["mode"] == mode and r["instr"] == instr:
            return r
    return None


def crash_rows():
    """原生 + 打开前缀缓存：每种指令长度的会话数、出错会话数、第一条错误。"""
    path = P(SRC["single"], "ms-native-prefix", "records.jsonl")
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        r = json.loads(line)
        if "_meta" in r:
            # 每个会话先写一行 _meta；服务崩了时客户端来不及写记录行，只剩 _meta —— 这种会话算“出错”
            a = r["_meta"]["args"]
            d = out.setdefault(a["instr"], {"s": 0, "fail": 0, "ok": 0, "n": 0, "err": "", "rec": 0})
            d["s"] += 1
            continue
        d = out.setdefault(r["instr"], {"s": 0, "fail": 0, "ok": 0, "n": 0, "err": "", "rec": 0})
        d["rec"] += 1
        bad = [q for q in r["requests"] if q.get("error")]
        d["fail"] += int(bool(bad))
        d["ok"] += sum(int(q.get("correct", False)) for q in r["requests"] if not q.get("error"))
        d["n"] += len(r["requests"])
        if bad and not d["err"]:
            d["err"] = str(bad[0]["error"])[:160]
    for d in out.values():
        lost = d["s"] - d["rec"]
        if lost > 0:
            d["fail"] += lost
            d["err"] = d["err"] or "服务进程退出，之后的请求 Connection refused（会话没有记录行）"
    return out


CR = crash_rows()


def server_log_grep(state, pattern, limit=1):
    p = P(SRC["single"], state, "server", "server.log")
    if not os.path.exists(p):
        return []
    rx = re.compile(pattern)
    hits = []
    for line in open(p, errors="ignore"):
        if rx.search(line):
            hits.append(line.strip()[:220])
            if len(hits) >= limit:
                break
    return hits


# ------------------------------------------------------------------ 页面零件
CSS = open(os.path.join(HERE, "style.css")).read()
parts = []
add = parts.append


def h2(id_, s):
    return f'<h2 id="{id_}">{s}</h2>'


def fig(svg_html, cap, src=""):
    s = f'<div class="small">来源：{src}</div>' if src else ""
    return f'<figure class="diagram">{svg_html}<figcaption>{cap}</figcaption>{s}</figure>'


def table(head, body, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def grouped(cats, ser, **kw):
    if not any(v is not None for _, _, vs in ser for v in vs):
        return "<div class='warn'>待测</div>"
    return S.grouped(cats, ser, **kw)


def code(s):
    return f"<code>{S.esc(s)}</code>"


def diff(a, b):
    return None if a is None or b is None else a - b


def sgn(x):
    return "—" if x is None else f"{x:+d}"


# ================================================================== 页面正文（page_body.py，共享本文件的全局变量）
exec(compile(open(os.path.join(HERE, "page_body.py")).read(), "page_body.py", "exec"), globals())


# ------------------------------------------------------------------ 给 LaTeX 汇报的数字宏（report/v2/chapters/g6final_numbers.tex）
def _tex_macros():
    L = ["% 自动生成：python report/v2/deep/build.py（数字来自 results/g6-final*、results/g6-nsys*；不要手改）"]
    alpha = {"short": "Short", "long": "Long", "xlong": "Xlong"}
    vname = {MSF: "MsFin", MSN: "MsNat", VOF: "VoFin", VON: "VoNat", "M* 最终(编码器同卡)": "MsSame"}
    mname = {"vws": "Vws", "vws+W": "VwsW", "rt": "Rt", "rt+W": "RtW", "chat-sys": "Chat"}

    def m(name, val):
        L.append(f"\\newcommand{{\\gf{name}}}{{{'--' if val is None else val}}}")
    for (v, mo, ins), r in U.items():
        if v in vname and mo in mname and ins in alpha:
            m(vname[v] + mname[mo] + alpha[ins], r["steady"])
    for (v, mo, ins), r in MU.items():
        if v in vname and mo in mname:
            m("Multi" + vname[v] + mname[mo], r["steady"])
    for lab, p in (("MsW", F_MS_W), ("MsN", F_MS_N), ("VoW", F_VO_W), ("VoN", F_VO_N), ("PowW", F_POW2_W)):
        if p:
            for k in ("front", "enc", "gap", "thk", "thk_moe", "thk_allreduce", "ttft"):
                m("Ph" + lab + k.replace("_", "").replace("thkmoe", "Moe").replace("thkallreduce", "Ar").capitalize(), f"{p[k]:.0f}" if k != "gap" or p[k] >= 1 else f"{p[k]:.1f}")
    nall = nanswers(U) + nanswers(MU)
    m("Nanswers", nall)
    m("Nok", sum(v["ok"] for v in U.values()) + sum(v["ok"] for v in MU.values()))
    for ins in INSTRS:
        if ins in CR:
            m("Crash" + alpha[ins], f"{CR[ins]['fail']}/{CR[ins]['s']}")
    for v, mo in [(x, y) for x in (MSF, VOF) for y in ("vws+W", "vws", "rt+W", "rt", "chat-sys")]:
        r = swr(v, mo, "xlong")
        if r:
            m("Sw" + vname[v] + mname[mo] + "Steady", r["ttft"].get("steady"))
            m("Sw" + vname[v] + mname[mo] + "New", r["ttft"].get("to_new"))
            m("Sw" + vname[v] + mname[mo] + "Back", r["ttft"].get("back"))
            m("Sw" + vname[v] + mname[mo] + "Follow", f"{r['correct']['sw_follow'][0]}/{r['correct']['sw_follow'][1]}")
    open(P("report/v2/chapters/g6final_numbers.tex"), "w").write("\n".join(L) + "\n")


_tex_macros()

# ------------------------------------------------------------------ 写出
FTOC = open(os.path.join(HERE, "ftoc.html")).read()   # 浮动目录（按 h2 / h3 自动生成，随滚动高亮）
html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>G6 最终对比：M* 与 vLLM-Omni</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>{CSS}</style></head><body><main>{''.join(parts)}<footer>生成：report/v2/deep/build.py · 数据：results/g6-final*、results/g6-nsys*、results/g6-ab（2026-12-17 重测）· RTX 5880 Ada</footer></main>{FTOC}</body></html>"""
out = os.path.join(HERE, "g6_deep_dive.html")
open(out, "w").write(html)
print("wrote", out, len(html))
