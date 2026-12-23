# 本文件由 build.py 用 exec 载入（共享 build.py 的全局变量：U、MU、AB、PH、SW、CR、helpers）。
# 结构：一 结论 → 二 场景与接口（是什么、怎么传）→ 三 原生 → 最终版 → 四 结果与原因 → 五 图形式 → 六 其他 → 附录。
import figs_iface as FI  # noqa: E402

# ================================================================== 额外数据
# 第六轮（12-22）M* 交接逐段：scripts/probes/g6_handoff_nsys.py 的每次回答时刻（相对发出提问，ms）
def _hn(ph, w="warm"):
    return load_json(f"{SRC['nsys_r6']}/{ph}/handoff-{w}.json") or {}


def hmed(ph, b, e, w="warm"):
    """第六轮 nsys：某变体每次回答 b → e 的中位数（ms）。"""
    v = [r[e] - (0.0 if b == "t0" else r[b]) for r in _hn(ph, w).get("turns", []) if e in r and (b == "t0" or b in r)]
    return round(st.median(v), 1) if v else None


IF = load_json("results/g6-vo-iface/5880/vo-final/iface.json")            # vLLM-Omni 视频流 / realtime 分段（计时版）
IFN = load_json("results/g6-vo-iface-nodeflate/5880/vo-final/iface.json")  # 同上，关 WebSocket 压缩
IFR = load_json("results/g6-vo-iface-rtitem/5880/vo-final/iface.json")     # realtime 条目级计时
IF6 = load_json(f"{SRC['rt6diag']}/vo-final6-nocomp/iface2.json")         # 2026-12-21：realtime V6 + 关压缩的计时版（新的最终版）
for _v in IF6.values():
    _v.setdefault("new", _v.get("new_tokens"))
WK = load_json(f"{SRC['single']}/ms-final/walks.json")                       # M* 第三轮最终版（3 卡）--log-stats 的 walk 计时（13.1 用）
WK7 = load_json(f"{SRC['final7']}/ms-fused/walks.json")                      # M* 最终·2 卡（合并节点）的 walk 计时（3.4 用）


def step_cost(tag):
    p = P(f"results/g6-final-stepcost/{M}/{tag}.jsonl")
    if not os.path.exists(p):
        return {}
    g = {}
    for line in open(p):
        r = json.loads(line)
        if r.get("error") or r.get("ttft_ms") is None:
            continue
        g.setdefault((r["kind"], r["n"]), []).append((r["ttft_ms"], r["prompt_tokens"]))
    return {k: (round(st.median(x[0] for x in v[1:])), v[0][1]) for k, v in g.items()}   # 每格第 1 次是冷的，去掉


SC = {t: step_cost(t) for t in ("mstar-native", "mstar-final", "vllm-omni-default", "vllm-omni-tuned")}

VO_SRC = "external/vllm-omni/vllm_omni/entrypoints/openai"
MS_SRC = "external/mstar-v2"
for _f in (f"{VO_SRC}/video_stream_base.py", f"{VO_SRC}/realtime/connection.py"):
    if "_mmdiag" in open(P(_f)).read():
        raise SystemExit(f"{_f} 里还有临时计时代码（_mmdiag），先还原再生成报告")


def _find(rel, anchor, nth=1):
    L = open(P(rel)).read().splitlines()
    idx = [i for i, l in enumerate(L) if anchor in l]
    if len(idx) < nth:
        raise SystemExit(f"{rel}: 找不到 {anchor!r}")
    return L, idx[nth - 1]


def loc(rel, anchor, nth=1):
    _, i = _find(rel, anchor, nth)
    return f"{rel}:{i + 1}"


def excerpt(rel, anchor, n, nth=1, hl=(), title=""):
    """从源码里原样摘 n 行（带行号）；hl 里的子串所在行高亮。"""
    L, i0 = _find(rel, anchor, nth)
    rows = []
    for i in range(i0, min(i0 + n, len(L))):
        s = S.esc(L[i])
        rows.append(f'<span class="ln">{i + 1:5d}</span>  ' + (f'<span class="hl">{s}</span>' if any(h in L[i] for h in hl) else s))
    t = f"{title} · " if title else ""
    return f'<details><summary>代码：{t}{rel}:{i0 + 1}（点开）</summary><pre>' + "\n".join(rows) + "</pre></details>"


def part(no, title, sub=""):
    return f'<div class="part">{no}　{title}<span>{sub}</span></div>'


def qa(q, a):
    return f'<div class="qa"><span class="q">{q}</span>{a}</div>'


def r0(x):
    return "—" if x is None else f"{x:.0f}"


MSF, MSN, MSP = "M* 最终", "M* 原生", "M* 原生+前缀缓存"
VOF, VON = "vLLM-Omni 最终", "vLLM-Omni 原生"
M2 = "M* 最终(编码器同卡)"      # 卡数对等：编码器与 Thinker 同卡，只在 2 张卡上计算
# “最终版”指第四轮之后的版本（PCIe allreduce + 主机算位置）；第三轮版本在 U 里改名保留（10.3 的前后对照用 HO，不受影响）。
# 单路数据来自 results/g6-handoff（12-18 测）；3 路数据（MU）12-18 用第四轮代码重测，第三轮的留在“·第三轮”名下。
R3SUF = "·第三轮"
for _new, _old in {MSF: "M* 最终+PCIe allreduce+主机算位置", M2: "M* 卡数对等版（编码器同卡+PCIe allreduce+主机算位置）"}.items():
    if any(k[0] == _old for k in HO):
        for _k in [k for k in U if k[0] == _new]:
            U[(_new + R3SUF,) + _k[1:]] = U.pop(_k)
        for _k, _v in HO.items():
            if _k[0] == _old:
                U[(_new,) + _k[1:]] = _v
# 第七轮（12-22）：报告按最终最优形式。M* 最终·2 卡 = 编码与 Thinker 合成一个节点（F3）；M* 两节点·2 卡 = 之前的 2 卡部署（对照）；
# M* 两节点·3 卡 = 两节点、编码器独占第 3 卡。三者同日依次跑（results/g6-final7）；缺的格子先用第六轮同日数据（results/g6-fuse）。
# 12-18 的旧数移到 “·12-18” 名下（10.3 的前后对照直接读 HO，不受影响）。
MT2 = "M* 两节点·2 卡"
R4SUF = "·12-18"
_F7MAP = {M2: ("M* 合并节点·2 卡", "M* 合并节点·2 卡"), MT2: ("M* 两节点·2 卡", "M* 2 卡（编码器同卡）"), MSF: ("M* 两节点·3 卡", "M* 3 卡（编码器独占）")}
for _disp, (_s7, _s6) in _F7MAP.items():
    _new = {k[1:]: v for k, v in F7.items() if k[0] == _s7}
    for k, v in FU.items():
        if k[0] == _s6:
            _new.setdefault(k[1:], v)
    if _new:
        for _k in [k for k in U if k[0] == _disp]:
            U[(_disp + R4SUF,) + _k[1:]] = U.pop(_k)
        for _k, _v in _new.items():
            U[(_disp,) + _k] = _v
X ={k: u(*k) for k in [(v, m) for v in (MSF, VOF) for m in ("vws", "vws+W", "rt", "rt+W", "chat-sys")]}
XN = {"vo_vws": u(VON, "vws"), "vo_rt": u(VON, "rt"), "vo_chat": u(VON, "chat-sys"), "ms_chat": u(MSN, "chat-sys")}
# 3 路：同样把最终版换成第四轮代码（12-18 重测，M* 与 vLLM-Omni 同日）；第三轮（12-17）的数保留在“·第三轮”名下，vLLM-Omni 12-17 的数单独放 MU_VO0
MU_VO0 = summarize(sorted(glob.glob(P(SRC["multi"], "vo-final-n3", "old-1217-records-c*.jsonl"))))
for _new, _old in {MSF: "M* 最终+PCIe allreduce+主机算位置", M2: "M* 卡数对等版（编码器同卡+PCIe allreduce+主机算位置）"}.items():
    if any(k[0] == _old for k in MU):
        for _k in [k for k in MU if k[0] == _new]:
            MU[(_new + R3SUF,) + _k[1:]] = MU.pop(_k)
        for _k in [k for k in MU if k[0] == _old]:
            MU[(_new,) + _k[1:]] = MU.pop(_k)
MUL = {(v, m): u(v, m, D=MU) for v in (MSF, M2, MSF + R3SUF, M2 + R3SUF, VOF) for m in ("vws+W", "rt+W", "chat-sys")}
F_MS_W, F_VO_W = ph("ms-final", True, True) or ph("ms-final", True), ph("vllm-omni", True, True) or ph("vllm-omni", True)
F_MS_N, F_VO_N = ph("ms-final", False, True) or ph("ms-final", False), ph("vllm-omni", False, True) or ph("vllm-omni", False)
F_POW2_W, F_POW2_N = ph("ms-pow2", True), ph("ms-pow2", False)
_fx = {v: (u(v, "vws") - u(v, "vws+W"), 2 * u(v, "vws+W") - u(v, "vws")) if u(v, "vws") and u(v, "vws+W") else (None, None) for v in (M2, MT2, MSF, VOF)}
IW, IR = IF6.get("vws+W") or IF.get("vws+W", {}), IF6.get("rt+W") or IF.get("rt+W", {})
_vgap = diff(X[(VOF, "rt+W")], X[(VOF, "vws+W")])

# ================================================================== 头部 + 目录
add('<div class="hero"><h1>G6：指令只发一次、之后只推帧——M* 与 vLLM-Omni 的接口、结果与原因</h1>'
    '<p class="meta">2026-12-17 至 12-22 · RTX 5880 Ada · Qwen3-Omni（只出文字）· 两边各分“原生”（上游）和“最终版”（本研究改过）· '
    '卡数：vLLM-Omni 2 卡；M* 最终版为 <b>2 卡</b>（视觉编码与 Thinker 合成一个节点，与 vLLM-Omni 卡数对等）；另列 <b>两节点·3 卡</b>（不合并，编码器独占第 3 卡，多路同时到达时的另一种放法）；'
    '另列 <b>M* 两节点·2 卡</b>（合并之前的 2 卡部署）作对照 · 图表里每个系统名后都标卡数</p></div>')
TOC = [("p1", "一　结论", []),
       ("p2", "二　场景与接口", [("s1", "1. 场景与测法"), ("s2", "2. 会话接口的消息格式与触发方式"),
                                       ("s3", "3. 各接口的完整流程与定位（时序图 + 代码）"), ("s4", "4. 每次回答的计算量"), ("s5", "5. 接口的模型适用范围")]),
       ("p3", "三　原生 → 最终版：改了什么", [("s6", "6. 部署与改动（M* 14 项、vLLM-Omni 11 项）"), ("s7", "7. vLLM-Omni realtime：改了什么、为什么、效果")]),
       ("p4", "四　单路：结果与原因", [("s8", "8. 单路结果"), ("s9", "9. 预热后首 token 的时间构成"), ("s10", "10. GPU 时间线与 M* 各轮优化")]),
       ("p5", "五　多路摄像头", [("s11", "11. 多路：同时到达时谁先出、谁在等")]),
       ("p6", "六　图形式", [("s12", "12. G6 的收益来源与 M* 的 walk 结构"), ("s13", "13. 图形式的价值，以及每次回答的固定开销")]),
       ("p7", "七　其他", [("s14", "14. 中途换指令"), ("s15", "15. 原生 M* 的崩溃与修复"),
                       ("s16", "16. RTX 5880 调优表"), ("s17", "17. 下一步"), ("s18", "18. 附录：代码位置、数据、复现")])]
add('<div class="toc card"><h4>目录（先结论，再接口与改动，再单路、多路的结果与原因，最后图形式）</h4><ol style="list-style:none;padding-left:0">'
    + "".join(f'<li><a href="#{i}"><b>{t}</b></a><ul>' + "".join(f'<li><a href="#{a}">{b}</a></li>' for a, b in subs) + "</ul></li>" for i, t, subs in TOC)
    + "</ol></div>")


def kpi(label, a, b, sub=""):
    if a is None or b is None:
        return f'<div class="kpi"><div class="l">{label}</div><div class="v">待测</div></div>'
    d = a - b
    tag = (f"<span class='tag t-ok'>M* 快 {-d} ms</span>" if d < 0 else (f"<span class='tag t-no'>M* 慢 {d} ms</span>" if d > 0 else "<span class='tag'>持平</span>"))
    return (f'<div class="kpi"><div class="l">{label}</div><div class="v"><span class="ms">{a}</span> <span class="small">对</span> '
            f'<span style="color:{VO}">{b}</span> <span class="small">ms</span></div><div>{tag}</div><div class="small">{sub}</div></div>')


def dd(a, b):
    return None if a is None or b is None else a - b


def nz(x):
    return "待测" if x is None else x


# ================================================================== 一 结论
add('<div id="p1"></div>' + part("一", "结论", "数字均为很长指令（约 3100 token）、稳态首 token 中位数；M* 最终·2 卡（合并节点）对 vLLM-Omni 2 卡（卡数对等），另列 M* 两节点·2 卡（合并前）和 M* 两节点·3 卡"))
_pm = lambda sy, mo, cf: (lambda r: round(r["median"]) if r else None)(PHM.get((sy, mo, cf)))
_px = lambda sy, mo, cf: (lambda r: round(max(r["rank"])) if r and r.get("rank") else None)(PHM.get((sy, mo, cf)))
_pl = _px   # “最慢的那个” = 按到达先后各路中位数里最大的
_prk = lambda sy, mo, cf: " / ".join(str(round(x)) for x in ((PHM.get((sy, mo, cf)) or {}).get("rank") or []))
S2, ST2, S3, SV = "M* 最终·2 卡", "M* 两节点·2 卡", "M* 两节点·3 卡", "vLLM-Omni 最终·2 卡"
SF, SR = S2, "M* 两节点·2 卡·12-22 重测"   # 13.5 的同日对照
LAB2, LABT2, LAB3 = "M* 最终·2 卡（合并节点）", "M* 两节点·2 卡（合并前）", "M* 两节点·3 卡"
COL2, COLT2 = "#134e4a", MS_PALE
add('<div class="grid4">'
    + kpi("单路 · 视频流 + 预热", u(M2, "vws+W"), u(VOF, "vws+W"), f"M* 最终·2 卡 / vLLM-Omni 2 卡；M* 两节点·2 卡 {nz(u(MT2, 'vws+W'))}，M* 两节点·3 卡 {nz(u(MSF, 'vws+W'))}")
    + kpi("单路 · realtime + 预热", u(M2, "rt+W"), u(VOF, "rt+W"), f"同上（vLLM-Omni realtime 已改，第 7 节）；两节点·2 卡 {nz(u(MT2, 'rt+W'))}，3 卡 {nz(u(MSF, 'rt+W'))}")
    + kpi("3 路错开到达 · 视频流 + 预热", _pm(S2, "vws+W", "0_333_667"), _pm(SV, "vws+W", "0_333_667"), f"两节点·2 卡 {nz(_pm(ST2, 'vws+W', '0_333_667'))}，3 卡 {nz(_pm(S3, 'vws+W', '0_333_667'))}")
    + kpi("3 路同时到达 · 视频流 + 预热", _pm(S2, "vws+W", "0_0_0"), _pm(SV, "vws+W", "0_0_0"),
          f"最慢的那个 {nz(_px(S2, 'vws+W', '0_0_0'))} 对 {nz(_px(SV, 'vws+W', '0_0_0'))}；两节点·2 卡 {nz(_pm(ST2, 'vws+W', '0_0_0'))}，3 卡 {nz(_pm(S3, 'vws+W', '0_0_0'))}")
    + '</div>')
_c0 = ["单路\n视频流+预热", "单路\nrealtime+预热", "单路\n聊天", "3 路错开\n视频流+预热", "3 路同时\n视频流+预热", "3 路同时\nrealtime+预热"]
_c0v = lambda v, sy: [u(v, "vws+W"), u(v, "rt+W"), u(v, "chat-sys"), _pm(sy, "vws+W", "0_333_667"), _pm(sy, "vws+W", "0_0_0"), _pm(sy, "rt+W", "0_0_0")]
add(fig(grouped(_c0, [(LAB2, COL2, _c0v(M2, S2)), (LABT2, COLT2, _c0v(MT2, ST2)), (LAB3, MS, _c0v(MSF, S3)), ("vLLM-Omni 最终·2 卡", VO, _c0v(VOF, SV))],
                width=1060, height=330, ylabel="稳态首 token 中位数（ms），很长指令"),
        "同一接口、同一客户端，两边都是最终版。浅色是 M* 合并节点之前的 2 卡部署，作对照。",
        f"{SRC['final7']}（M* 单路，三种部署同日）、{SRC['rt6']}（vLLM-Omni 单路）、{SRC['fusemulti']}（M* 最终·2 卡多路）、{SRC['phase']}、{SRC['phase6']}（其余多路）"))
_vo_rt_old, _vo_rt_new = u(VOF_OLD, "rt+W"), u(VOF, "rt+W")
_sd = [dd(u(M2, m, i), u(VOF, m, i)) for m in ("vws+W", "rt+W", "chat-sys") for i in INSTRS]
_sd = [x for x in _sd if x is not None]
_st = ("单路：卡数对等" + (f"时 M* 都快，快 {-max(_sd)}–{-min(_sd)} ms" if max(_sd) < 0 else (f"时 M* 都慢，慢 {min(_sd)}–{max(_sd)} ms" if min(_sd) > 0 else f"时互有快慢（M* −{-min(_sd)} 至 +{max(_sd)} ms）"))) if _sd else "单路：卡数对等"
_mx = lambda sy: f"{nz(_pm(sy, 'vws+W', '0_0_0'))}（{_prk(sy, 'vws+W', '0_0_0')}）"
_concl = [
    (_st, f"各 2 卡、很长指令：视频流 + 预热 M* {nz(u(M2, 'vws+W'))}、vLLM-Omni {nz(u(VOF, 'vws+W'))} ms；realtime + 预热 {nz(u(M2, 'rt+W'))} 对 {nz(u(VOF, 'rt+W'))} ms；聊天 {nz(u(M2, 'chat-sys'))} 对 {nz(u(VOF, 'chat-sys'))} ms。"
        f"短、长指令视频流 + 预热 {nz(u(M2, 'vws+W', 'short'))} / {nz(u(M2, 'vws+W', 'long'))} 对 {nz(u(VOF, 'vws+W', 'short'))} / {nz(u(VOF, 'vws+W', 'long'))} ms。"
        f"合并节点之前（两节点·2 卡）很长指令视频流 + 预热 {nz(u(MT2, 'vws+W'))} ms（第 8 节）。"
        "很长指令下 M* 预热后的领先要打折扣：这组指令正好让 M* 少补齐，约占 7 ms，换别的指令长度不一定有（10.4）。"),
    ("vLLM-Omni realtime：改了 3 处会话层代码 + 关压缩，追上了视频流", f"图像条目到达即解码、回送不带图、会话大小按条目缓存，再关掉 WebSocket 压缩：realtime + 预热（2 卡）{nz(_vo_rt_old)} → {nz(_vo_rt_new)} ms，"
        f"视频流 + 预热 {nz(u(VOF, 'vws+W'))} ms。省下的全在进引擎之前（第 7 节）。所以上一版“M* 的 realtime 明显快”主要是 vLLM-Omni 会话层的开销，不是引擎差别。"),
    ("多路：只有提问同时到达才有差别，差在排队方式", f"3 路错开到达：M* 最终·2 卡 {nz(_pm(S2, 'vws+W', '0_333_667'))}、vLLM-Omni 2 卡 {nz(_pm(SV, 'vws+W', '0_333_667'))} ms，等于单路。"
        f"3 路同时到达，中位数（括号里按到达先后各路）：M* 最终·2 卡 {_mx(S2)}，vLLM-Omni {_mx(SV)}，M* 两节点·2 卡 {_mx(ST2)} ms。"
        "vLLM-Omni 第一个单独算一步，后两个赶不上这一步，等它算完再并成一批；M* 两节点时一个接一个出；合并节点后后两个也几乎同时出（第 11 节）。"
        f"6 路同时：中位数 {nz(_pm(S2, 'vws+W', '0_0_0_0_0_0'))} 对 {nz(_pm(SV, 'vws+W', '0_0_0_0_0_0'))} ms，最慢的那个 {nz(_px(S2, 'vws+W', '0_0_0_0_0_0'))} 对 {nz(_px(SV, 'vws+W', '0_0_0_0_0_0'))} ms。"),
    ("图形式的价值在放置：第 3 张卡在多路同时到达时有用", f"M* 编码器独占一卡（3 卡）：3 路同时 {nz(_pm(S3, 'vws+W', '0_0_0'))} 对最终·2 卡 {nz(_pm(S2, 'vws+W', '0_0_0'))} ms、6 路 {nz(_pm(S3, 'vws+W', '0_0_0_0_0_0'))} 对 {nz(_pm(S2, 'vws+W', '0_0_0_0_0_0'))} ms；单路、错开时没有作用。"
        f"代价是两个节点之间的交接：每次回答 GPU 空等约 {nz(hmed('ms-3c', 'enc_gpu_e', 'thk_gpu_s'))} ms（13.4），所以单路 3 卡比最终·2 卡慢 {nz(dd(u(MSF, 'vws+W'), u(M2, 'vws+W')))} ms。"),
    ("最终·2 卡这一轮的改动：编码与 Thinker 合成一个节点", f"同为 2 卡、同日：很长指令视频流 + 预热 {nz(u(MT2, 'vws+W'))} → {nz(u(M2, 'vws+W'))} ms，不预热 {nz(u(MT2, 'vws'))} → {nz(u(M2, 'vws'))} ms；"
        f"编码完到 Thinker 开始的 GPU 空等 {nz(hmed('ms-enc0', 'enc_gpu_e', 'thk_gpu_s'))} → {nz(hmed('ms-fused', 'prep_gpu_e', 'thk_gpu_s'))} ms。"
        f"多路同时到达（同日）：3 路中位 {nz(_pm(SR, 'vws+W', '0_0_0'))} → {nz(_pm(SF, 'vws+W', '0_0_0'))}、6 路 {nz(_pm(SR, 'vws+W', '0_0_0_0_0_0'))} → {nz(_pm(SF, 'vws+W', '0_0_0_0_0_0'))} ms，最慢的那个 {nz(_px(SR, 'vws+W', '0_0_0'))} → {nz(_px(SF, 'vws+W', '0_0_0'))}、{nz(_px(SR, 'vws+W', '0_0_0_0_0_0'))} → {nz(_px(SF, 'vws+W', '0_0_0_0_0_0'))} ms。"
        "指令单独成 walk 再跳过不划算：指令已在图像 walk 里 0 计算，拆开反而多付一个 walk（12.2、13.5）。"),
    ("预热后的首 token 由什么构成", f"首 token ≈ 固定约 {_fx[M2][1]} ms + 每帧约 {_fx[M2][0]} ms（M* 最终·2 卡；vLLM-Omni 2 卡 {_fx[VOF][1]} + {_fx[VOF][0]}）。预热只挪走较早那帧；固定部分中，MoE 层每次前向把权重从显存读入计算单元一遍就要约 30 ms（第 9 节）。"
        f"这两个数按很长指令算，M* 的含档位补齐的影响：短指令时不预热 − 预热只有 {nz(dd(u(M2, 'vws', 'short'), u(M2, 'vws+W', 'short')))} ms（10.4）。"),
    ("G6 就是 KV 复用", "指令 0 计算、语音分区不跑、较早那帧不重算，两边都做到了。M* 没有单独的“文本 walk”可跳：指令和帧在同一个 prefill_vision 步里（第 12 节）。"),
    ("原生 M* 不能直接用", f"原生只有聊天接口、不开前缀缓存（很长指令 {XN['ms_chat']} ms，2 卡）；打开前缀缓存后长指令崩溃，最终版修好（第 15 节）。"),
]
add('<div class="grid">' + "".join(f'<div class="card"><h4>{a}</h4><p>{b}</p></div>' for a, b in _concl) + '</div>')

# ================================================================== 二 场景与接口
add('<div id="p2"></div>' + part("二", "场景与接口", "是什么、怎么传、每次回答算了什么"))
add(h2("s1", "1. 场景与测法"))
add(fig(F.pacing_svg(), "第 i 帧在 i × 0.5 s 到；第一次提问在 0.5 s（第 2 帧到时），之后每秒一次，每次正好 2 帧。", "bench/instr_once.py（--start 0.5；frame_at = i / fps）"))
add(table(["项", "设置"], [
    ["场景", "第一次发指令；之后客户端只推帧（每秒 2 帧）；每秒回答一次，只看上次回答之后新到的 2 帧；换指令时只发新指令"],
    ["画面与问题", "640×480 JPEG（约 75 KB）；每秒换一种颜色；指令要求报最新一帧的颜色，之后每轮只发帧、不带问题文字；max_tokens 8，temperature 0"],
    ["指令长度", "短 / 长 / 很长 ≈ 20 / 800 / 3100 token（系统提示 + 任务说明）"],
    ["首 token 计时", "从触发那一刻（realtime：response.create 发出；视频流：video.query 发出；聊天：请求发出）到第一个文字增量"],
    ["稳态", "每个会话去掉第一次回答，其余取中位数；每格 2–3 个会话 × 20 次回答"],
    ["卡", "vLLM-Omni 2 卡（Thinker TP2，视觉编码在 Thinker 模型里）。M* 最终版是 <b>2 卡</b>（卡数对等：Thinker TP2，视觉编码合进 Thinker 节点、两张卡各算一份；第 3 卡只放只出文字时不运行的音频编码器和语音部分，不参与计算）；另一种放法：<b>两节点·3 卡</b>（不合并，编码器独占第 3 卡）。对照：<b>M* 两节点·2 卡</b>（合并之前：编码器节点与 Thinker rank 0 同卡）。M* 三种部署的单路数据同日依次测（12-22）；M* 原生：编码器与 Thinker rank 0 同卡。"],
]))
add(fig(F.prewarm_seq_svg(), "预热最多省一帧：较早那帧早到 0.5 s，可以先算；较新那帧和提问同时到，任何框架都只能现算。", "两边协议相同"))

# ---------------------------------------------------------------- 2. 事件
add(h2("s2", "2. 会话接口的消息格式与触发方式"))
add(fig(FI.ws_event_svg(), "一个会话 = 一条 WebSocket 连接；连接上每条消息是一个 JSON，<b>\"type\" 的值就是事件类型</b>。", "bench/instr_once.py 实际发的消息（截取）"))
_img = 74532
_sizes = {"rt": len(json.dumps({"type": "response.create", "response": {"output_modalities": ["text"], "max_output_tokens": 8}})),
          "vws": len(json.dumps({"type": "video.query", "text": ""}))}
try:
    sys.path.insert(0, ROOT)
    from bench.instr_once import SYSTEM, TEXTS, data_url, make_frame  # noqa: E402
    _jpg = make_frame("x", 3, 2, 640, 480)[0]
    _img = len(_jpg)
    _sizes["chat"] = len(json.dumps({"messages": [{"role": "system", "content": SYSTEM + "\n\n" + TEXTS["xlong"][0]},
                                                 {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(_jpg)}}] * 2}],
                                    "max_tokens": 8, "stream": True}))
    _sizes["frame"] = len(json.dumps({"type": "video.frame", "data": data_url(_jpg).split(",", 1)[1], "frame_id": "3", "pts_ms": 1500}))
except Exception as e:  # noqa: BLE001
    print("message sizes:", e)
add(fig(FI.trigger_svg(_sizes), "realtime、视频流的“触发”只是一条几十字节的小消息：指令和帧在这之前已经存在会话里。聊天接口没有会话，每次请求都带指令全文和 2 帧。",
        "字节数按 bench/instr_once.py 实际发的 JSON 计算（很长指令、640×480 帧）"))
add(table(["接口", "客户端发的事件（type → 主要字段）", "服务端回的事件", "每帧一条消息多大"], [
    ["vLLM-Omni / M*<br><b>/v1/realtime</b>（M* 为 ?duplex=0）", "session.update → session.instructions、truncation、prewarm<br>conversation.item.create → item（一条 user 消息，内容是 input_image）<br>"
     "<b>response.create</b> → response（只有输出设置）<br>conversation.item.delete → item_id",
     "session.updated、conversation.item.added / done、response.created、response.output_text.delta、response.done", f"约 {_sizes.get('frame', 0) // 1000} KB（base64 图）"],
    ["vLLM-Omni / M*<br><b>/v1/video/chat/stream</b>", "session.config（必须第一条）→ system_prompt、max_frames、prewarm、consume_frames、history_messages<br>video.frame → data（base64）<br>"
     "<b>video.query</b> → text（可空）<br>session.update → system_prompt（换指令）<br>video.done",
     "video.frame.ack（vLLM-Omni）、response.start、response.text.delta、response.text.done、session.updated、session.done", f"约 {_sizes.get('frame', 0) // 1000} KB"],
    ["两边 <b>/v1/chat/completions</b>", "一次 HTTP POST：messages = [system: 指令全文] + [user: 2 帧 image_url]，stream: true", "SSE：data: {choices: [{delta}]}", f"每次请求约 {_sizes.get('chat', 0) // 1000} KB"],
]))
add(qa("<b>触发消息只含输出设置，不含帧和指令</b>",
       "realtime：<code>{\"type\":\"response.create\",\"response\":{...}}</code>，response 里只有输出设置，<b>没有 input、没有文本</b>，意思是“按会话里现有的内容回答”。"
       "视频流：<code>{\"type\":\"video.query\",\"text\":\"\"}</code>，text 是空串，服务端不往提示里加文字。两者都不带帧、不带指令。"))

# ---------------------------------------------------------------- 3. 流程
add(h2("s3", "3. 各接口的完整流程与定位（时序图 + 代码）"))
add('<div class="callout">共同点：四个 WebSocket 接口都只改<b>会话层</b>（处理 WebSocket 的代码），引擎、调度器、模型不动。① 指令存在会话里；② 每次回答前会话层拼出完整提示，指令在最前；'
    '③ 交给引擎，走和聊天请求同一条路；④ 指令那段每次 token 相同，靠引擎的前缀缓存命中。差别在：帧到了做什么、谁触发、回送什么、预热是否真正生效。</div>')
add("<h3>3.1 聊天接口（基线：无状态）</h3>")
add(fig(FI.seq_chat(), "每次回答一个独立请求，指令全文和 2 帧都重发；服务端不记会话，指令靠前缀缓存命中，但每次都要重新传、重新分词。", "bench/instr_once.py --mode chat-sys"))
add("<h3>3.2 vLLM-Omni 视频流 /v1/video/chat/stream</h3>")
add(fig(FI.seq_vo_vws(IW), f"最终版（预热、回答后取走帧）。图中毫秒数是计时版的中位数（很长指令，{IW.get('n', '?')} 次回答）。帧到达时就在线程里解码，回答时图已经是 PIL。",
        f"{SRC['rt6diag']}/vo-final6-nocomp（diag.log + shim.log）"))
add(excerpt(f"{VO_SRC}/video_stream_base.py", "if frame_data not in frame_pil_cache and frame_data not in frame_ready:", 9, hl=("to_thread", "md5"), title="帧一到就在线程里解码"))
add(excerpt(f"{VO_SRC}/video_stream_base.py", 'request_id = f"video-{uuid.uuid4().hex[:12]}"', 21, hl=("_cancel_warmup()", "consume_frames", "frame_buffer.clear()"), title="提问：取消预热、取走帧"))
add(excerpt(f"{VO_SRC}/video_stream_base.py", "def _build_frame_image_parts(", 21, hl=('"image_pil"',), title="提示里的图是已解码的 PIL"))
add("<h3>3.3 vLLM-Omni realtime /v1/realtime</h3>")
add(fig(FI.seq_vo_rt(IR), f"最终版（单遍渲染、预热、图像条目到达即解码、回送不带图、会话大小按条目缓存；服务关 WebSocket 压缩）。紫色是相对上游的改动，改动前的样子和每项的效果见第 7 节。图中毫秒数为计时版中位数（{IR.get('n', '?')} 次回答）。",
        f"{SRC['rt6diag']}/vo-final6-nocomp"))
add(excerpt(f"{VO_SRC}/realtime/connection.py", "async def _handle_item_create(", 30, hl=("_send_conversation_item_added_and_done", "_mm_decode_item", "_mm_start_warm"), title="图像条目：回送、到达即解码（最终版）或立即预热（只开 prewarm 时）"))
add(excerpt(f"{VO_SRC}/realtime/connection.py", "async def _handle_response_create_inner(", 14, hl=("_mm_cancel_warm", "_mm_frames_ready", "_truncate_prompt_items"), title="response.create：取消预热、等图解完、渲染"))
add("<h3>3.4 M* 视频流 / realtime（最终版补丁新增，协议与 vLLM-Omni 相同）</h3>")
_W34, _f34 = (WK7, True) if WK7 else (WK, False)
_wk = lambda k: _W34.get(k, {})
_m34 = lambda k: {"front": _wk(k).get("timeline_ms", {}).get("recv → preprocess done"),
                  "enc": _wk(k).get("walk_all_ms", {}).get("vision_encoder/prefill_vision"),
                  "thk": _wk(k).get("walk_all_ms", {}).get("Thinker/prefill_vision")}
_src34 = f"{SRC['final7']}/ms-fused" if _f34 else f"{SRC['single']}/ms-final"
add(fig(FI.seq_ms(_m34("vws+W:xlong"), "vws", fused=_f34), ("M* 最终·2 卡" if _f34 else "M* 第三轮最终·3 卡") + " 视频流（预热、取走帧）。会话层在 Rust 前端；解码、模板、分词在独立的 data worker 进程；"
        + ("视觉编码在 Thinker 节点里跑（合并节点，13.5）。" if _f34 else "编码器和 Thinker 是图上两个节点。") + "毫秒数来自 M* 的请求时间线（--log-stats）。",
        f"{_src34}/server/request_stats.log → walks.json（scripts/probes/g6_final_mstar_walks.py）"))
add(fig(FI.seq_ms(_m34("rt+W:xlong"), "rt", fused=_f34),
        "M* realtime：消息和 vLLM-Omni 相同，但回送的条目只带 id、不带图；所以 M* 的 realtime 和视频流几乎一样快。", f"{MS_SRC}/rust/server/src/video_session.rs"))
add(excerpt(f"{MS_SRC}/rust/server/src/video_session.rs", '"video.frame" => {', 26, nth=2, hl=("warm.start", "warm.stop", "std::mem::take", "submit("), title="M* 视频流：帧、提问"))
add(excerpt(f"{MS_SRC}/rust/server/src/video_session.rs", "items.push(RtItem { id: id.clone()", 8, hl=('"status": "completed"',), title="M* realtime：回送只带 id"))
add(f'<p class="small">M* 上游 /v1/realtime 只收音频（{loc(f"{MS_SRC}/rust/server/src/realtime/conversation.rs", "takes only a user message of input_audio parts")}），所以 realtime 半双工是补丁新加的，'
    f'走 /v1/realtime?duplex=0（{loc(f"{MS_SRC}/rust/server/src/realtime/mod.rs", "duplex")}）。补丁还加了一个服务端自己数帧、凑满 2 帧就回答的 /v1/video/stream，本轮对比不用。</p>')
add("<h3>3.5 并排对比</h3>")
add(table(["", "vLLM-Omni 视频流", "vLLM-Omni realtime", "M* 视频流 / realtime", "聊天接口"], [
    ["上游有没有", "有（原生预热总开）", "有（无预热）", "<span class='tag t-no'>没有</span> 补丁新增", "有"],
    ["指令放在哪", "config.system_prompt", "s.config.instructions", "Rust 会话结构体", "每次请求里"],
    ["帧存成什么", "缓冲 + 线程里预解码的 PIL", "会话里一条消息（base64 字符串）；最终版另在线程里解成 PIL", "data URL 列表", "—"],
    ["帧到达时做什么", "解码 + 预热（max_tokens 1）", "上游：回送两遍整图；最终版：回送不带图、解码 + 预热", "预热（max_tokens 1）", "—"],
    ["谁触发回答", "客户端 video.query", "客户端 response.create", "同左两列", "请求本身"],
    ["旧帧怎么不参与", "原生：滑动缓冲（帧错位）；最终版：回答后取走", "客户端发 conversation.item.delete", "取走 / delete", "—"],
    ["提示结构", "原生：[指令] + [最近 2 轮问答] + [2 帧]；最终版：[指令] + [2 帧]", "[指令] + [图] × 2", "[指令] + [2 帧]", "[指令] + [2 帧]"],
    ["图在哪一步解码", "帧到达时（线程）", "上游：回答时（渲染 + 处理器）；最终版：到达时（线程）", "data worker（文件记忆，较早那帧预热时已做）", "回答时"],
    ["预热是否生效", "原生：只省解码和编码，KV 对不上；最终版：是", "最终版：是", "是", "没有预热"],
]))

add("<h3>3.6 realtime 与视频流：两个接口的定位</h3>")
add(table(["", "realtime /v1/realtime", "视频流 /v1/video/chat/stream"], [
    ["协议来源", "OpenAI Realtime API（兼容 OpenAI 的 SDK 和客户端）", "vLLM-Omni 自定义（M* 最终版沿用同一协议）"],
    ["设计面向", "通用多轮对话：语音为主，也可插入文字、图片条目", "连续摄像头画面：帧持续到达，随时对“最近几帧”提问"],
    ["会话里存什么", "一串对话条目（用户消息、模型回答）；<b>客户端</b>负责增删（本测试每次回答后 conversation.item.delete 删旧帧）", "<b>服务端</b>的帧缓冲：最多 max_frames 帧，满了丢最老的；最终版回答后取走"],
    ["何时回答", "客户端发 response.create；语音输入时也可由服务端检测说话结束自动触发", "客户端发 video.query；子类可设置按帧自动触发"],
    ["帧的专门处理", "上游没有：图像只是一种条目内容，回答时才解码（本研究补上了到达即解码，第 7 节）", "到达即在线程里解码；相似帧过滤（EVS）；按内容去重；预热"],
    ["回给客户端", "每个条目回送 conversation.item.added / done（协议规定；上游带整图，最终版不带）", "可选的 video.frame.ack（几十字节）"],
]))
add('<p class="small">两者在 G6 里能完成同样的事；区别在通用性和对视频的专门优化。需要兼容 OpenAI 客户端、混合语音 / 文字 / 图片对话时用 realtime；纯摄像头流用视频流。'
    f'来源：{loc(f"{VO_SRC}/video_stream_base.py", "Protocol:")}（协议说明）、{VO_SRC}/video_frame_filter.py（EVS）、{loc(f"{VO_SRC}/realtime/connection.py", "ServerVad")}（语音自动触发）。</p>')

# ---------------------------------------------------------------- 4. 算了什么
add(h2("s4", "4. 每次回答的计算量"))
_tok = [("M* 原生 · 聊天（不开前缀缓存）", 0, MS_PALE, "每次整段重算"),
        ("vLLM-Omni 原生 · 视频流（帧错位）", 3136, VO_PALE, "预热只省了较早那帧的解码和编码"),
        ("M* 最终 · 不预热 / 聊天", 3072, MS, "命中指令（按 128 token 一页）"),
        ("vLLM-Omni 最终 · 不预热 / 聊天", 3136, VO, "命中指令（按块）"),
        ("M* 最终 · 预热", 3456, MS, "命中指令 + 较早那帧"),
        ("vLLM-Omni 最终 · 预热", 3768 - int(IW.get("new", 312)), VO, "命中指令 + 较早那帧")]
add(fig(FI.token_rows_svg(_tok), "很长指令时一次回答的提示约 3768 token。斜线 = 前缀缓存命中、不算；色块 = 这次要算的 token。预热后两边都只新算较新那一帧，很长指令时约 300 token（其他指令长度 M* 可能到约 430，见 10.4）。",
        "M*：records.jsonl 的会话前缀计数；vLLM-Omni 最终：shim.log 的 prefix_lookup（results/g6-vo-iface）；vLLM-Omni 原生视频流：第二轮 shim 计数（results/g6-v2-breakdown，上游代码本轮未变）"))
add(qa("<b>vLLM-Omni 原生视频流：预热未能复用 KV（帧位置错位）</b>",
       "缓冲满 2 帧时丢最老的一帧、回答后不清空：预热时提示是 [指令][历史][f2k][f2k+1]，回答时是 [指令][历史][f2k+1][f2k+2]，同一帧换了位置，前缀从第一帧就分叉。"
       "历史只在回答结束时更新，预热和回答看到的历史相同，不是原因。最终版的 consume_frames（回答后取走帧）修好了这一点。"))

# ---------------------------------------------------------------- 5. 适用性
add(h2("s5", "5. 接口的模型适用范围"))
add(table(["接口", "和模型的关系", "Qwen3-Omni", "BAGEL", "限制"], [
    ["vLLM-Omni realtime", "通用：用该模型的聊天模板渲染（chat_handler._preprocess_chat）", "<span class='tag t-ok'>可用</span>", "<span class='tag t-ok'>可用</span>（第二轮实测）", "默认自动截断会丢掉图，长指令要设 truncation: disabled"],
    ["vLLM-Omni 视频流", f"<b>处理器只有 Qwen 一种</b>：create_streaming_video_handler 总是返回 QwenOmniStreamingVideoHandler（{loc(f'{VO_SRC}/serving_video_stream.py', 'return QwenOmniStreamingVideoHandler(')}）",
     "<span class='tag t-ok'>可用</span>", "<span class='tag t-mid'>能跑</span> 走的是 Qwen 的处理器", "预热要求 Thinker 开前缀缓存且只出文字"],
    ["M* 视频流 / realtime", "通用：走模型的聊天适配器，和 /v1/chat/completions 同一条路", "<span class='tag t-ok'>可用</span>", "<span class='tag t-ok'>可用</span>（第二轮实测）", "目前只出文字；预热请求必须和正式回答渲染成同样的 token"],
]))
add('<div class="grid"><div class="card"><h4>指令 KV 能复用的条件（与框架无关）</h4><ul>'
    '<li>指令在提示最前面，每轮渲染成<b>完全相同的 token</b>；前面不能有每轮变的东西（时间戳、历史）。</li>'
    '<li>按整块命中：vLLM-Omni 按块，M* 128 token 一页；不满一块的尾巴不复用。</li>'
    '<li>标准因果注意力：KV 只依赖前面的 token。循环 / 线性注意力要另存状态快照（未测）。</li>'
    '<li>图像位置只依赖前缀（Qwen 的 M-RoPE、BAGEL 都是），前缀相同就精确复用。</li></ul></div>'
    '<div class="card"><h4>BAGEL 上的坑：“渲染相同”不一定成立</h4><ul>'
    '<li>BAGEL 的模板：只有图的 user 轮按无角色格式渲染（_render_bare），带文字的轮按角色格式。</li>'
    '<li>只发指令的预热和之后“指令 + 图”的回答，指令那段 token 不一样，预热白做。</li>'
    '<li>做法：换指令时的预热带上一帧，让提示结构和正式回答相同。</li>'
    '<li>启示：任何“提前算指令”的方案都要先确认模板对两种提示渲染出相同的指令 token。</li></ul></div></div>')

# ================================================================== 三 原生 → 最终版
add('<div id="p3"></div>' + part("三", "原生 → 最终版", "两边各只有两个状态：原生 = 上游代码 + 上游配置；最终版 = 本研究的补丁 + 配置"))
add(h2("s6", "6. 部署与改动"))
add(fig(F.deploy_svg(), "M* 最终·2 卡：编码合进 Thinker 节点（mstar_fused_pcie.yaml + MSTAR_FUSE_VISION=1）；M* 两节点·3 卡：编码器节点放 rank 2（mstar_final_pcie.yaml）；对照的两节点·2 卡：编码器节点放 rank 0（mstar_final_enc0_pcie.yaml）。",
        "configs/g6final/mstar_fused_pcie.yaml、mstar_final_pcie.yaml、mstar_final_enc0_pcie.yaml"))
_no, _ok = "<span class='tag t-no'>{}</span>", "<span class='tag t-ok'>{}</span>"
add("<h3>M* 最终版相对原生：共 14 项（代码 11 项 + 配置 3 项）</h3>")
_scv = lambda t, k: SC[t][k][0] if SC.get(t) and k in SC[t] else None
_g2 = (_scv("mstar-native", ("image", 2)) - _scv("mstar-native", ("image", 1)), _scv("mstar-final", ("image", 2)) - _scv("mstar-final", ("image", 1))) if all(SC.values()) else None
_b1 = (_scv("mstar-native", ("image", 1)), _scv("mstar-final", ("image", 1))) if all(SC.values()) else None
add(table(["类别", "做了什么", "原因 → 效果（实测）", "开关（代码位置）", "轮次"], [
    ["接口", "视频流 /v1/video/chat/stream、半双工 /v1/realtime?duplex=0，协议与 vLLM-Omni 相同", "原生只有聊天接口，realtime 只收音频；有了才能用同一个客户端做本场景", "路由总在（rust/server/src/video_session.rs）", "2"],
    ["复用", "预热：较早那帧一到就算 [指令 + 该帧]（max_tokens 1）", "回答时只新算较新那帧；省约一帧的时间（第 9 节，约 40 ms）", "会话字段 prewarm", "2"],
    ["复用", "编码器输出按图像内容缓存；存储用预先分配的锁页内存 + 异步拷贝", "预热编过的帧，回答时不再编码；存储单次约 5 ms → 0.2 ms（端到端在噪声内）", "MSTAR_ENCODER_CACHE_MB（--encoder-cache-mb）；MSTAR_ENCODER_CACHE_SYNC=1 回到同步", "2、3"],
    ["复用", "处理过的图像文件按内容记住 + 预处理缓存（像素 bf16）", "较早那帧回答时不再解码、处理", "MSTAR_MEDIA_KEYS、MSTAR_PREPROCESS_CACHE_MB、MSTAR_MAX_MEDIA_FILES", "3"],
    ["复用", "指令分词缓存：系统块（第一个用户轮之前）的分词结果缓存", "原生每次整段分词约 6 ms，之后只分后面的部分（逐 token 校验一致）", "MSTAR_TOKEN_CACHE=1", "3"],
    ["正确性", "TP2 分块 prefill 的前缀缓存修复：前缀只在第 1 块决定；TP leader 先租前缀再量长度", "原生打开前缀缓存后长指令崩溃（第 15 节）；修后不崩，分块请求也能命中", "MSTAR_F1（默认开）、MSTAR_F2=1；engine.py、micro_scheduler.py", "2"],
    ["计算量", "相邻的图并成一组：一次编码、一次 prefill", ("原生每张图一对 walk，2 张图比 1 张多 %s ms；并组后只多 %s ms（13.2）" % _g2) if _g2 else "2 张图的额外开销大幅下降（13.2）", "MSTAR_GROUP_IMAGES=16", "3"],
    ["计算量", "CUDA 图档位贴步长：Thinker 加 320/384/640/704/768，视觉编码加 1280/2560", ("原生档位是 2 的幂（312→512、1200→2048 要补齐）；1 张图 %s → %s ms（13.2）" % _b1) if _b1 else "少补齐（13.2）", "配置 prefill_token_buckets", "3"],
    ["计算量", "RTX 5880 的 MoE 分块表", "MoE prefill 快约 40%；原生没有这张表", "MSTAR_KERNEL_TABLES=configs/kernel_tables", "3"],
    ["同步", "Thinker 的 TP allreduce 换 FlashInfer 的 PCIe IPC 实现，包成自定义算子，CUDA 图里也能用", "两卡之间只有 PCIe：每次回答 allreduce 约 12–18 → 8.8 ms；端到端 −3 至 −11 ms（10.3）", "配置 tp_allreduce: pcie_ipc（mstar/distributed/all_reduce.py）", "4"],
    ["同步", "分组图像行的 MRoPE 位置在主机上一次算好、一次拷到 GPU", "原来每张图几次 .item() 同步和十几个小核；端到端 −1 至 −5 ms，结果逐位相同（10.3）", "MSTAR_A2=1（qwen3_omni/submodules.py）", "4"],
    ["结构", "视觉编码与 Thinker 合成一个节点（只用于 2 卡）：prefill_vision 只剩 Thinker 节点，编码在它的 prepare_inputs 里跑，两张 TP 卡各算一份，编码输出缓存照用",
     f"两节点时编码完到 Thinker 开始 GPU 空等 {nz(hmed('ms-enc0', 'enc_gpu_e', 'thk_gpu_s'))} ms（登记、传输、调度、plan，13.4），合并后 {nz(hmed('ms-fused', 'prep_gpu_e', 'thk_gpu_s'))} ms；同日 2 卡视频流 + 预热很长指令 {nz(u(MT2, 'vws+W'))} → {nz(u(M2, 'vws+W'))} ms（13.5）",
     "MSTAR_FUSE_VISION=1 + mstar_fused_pcie.yaml（qwen3_omni/submodules.py 的 FusedVision）", "6"],
    ["部署", "编码器放哪张卡：只是配置里 node_groups 的 ranks", "放 rank 2（3 卡）：多路同时到达时编码与 Thinker 并行，中位数最低；不合并、放 rank 0（2 卡）只作对照（13.3）", "mstar_final_pcie.yaml / mstar_final_enc0_pcie.yaml（代码没写死）", "3、4"],
    ["部署", "Talker / Code2Wav 不建 CUDA 图；Thinker KV 池 1024 页", "只为在 48 GB 的 5880 上能启动（原生也要开），与本场景无关", "MSTAR_SPEECH_NODES_EAGER=1；max_num_pages: 1024", "2"],
]))
add('<p class="small">“轮次”：第几轮加入（细节见附录与 patches/g6final/README.md；第六轮 = 12-22）。每一项的开关关掉就回到上游行为。2 卡部署时第 3 张卡仍放着不运行的 Talker / Code2Wav 权重，只出文字时不参与计算；能否把它们整个去掉没有测。</p>')
add("<h3>vLLM-Omni 最终版相对原生：共 11 项（会话层代码 9 项 + 启动参数 1 项 + 配置 1 项）</h3>")
_r6 = (IF6.get("rt+W", {}).get("ttft"), load_json(f"{SRC['rt6diag']}/vo-final6-comp/iface2.json").get("rt+W5", {}).get("ttft"))
_cg = "<span class='tag' style='background:#ede9fe;color:#6d28d9'>改</span> "
add(table(["#", "做了什么", "原因（原生的问题）", "目的", "效果（实测）", "开关（不开 = 上游）", "轮次"], [
    ["1", _cg + "视频流：回答后取走用过的帧（consume_frames）", "上游缓冲满了才丢最老一帧、回答后不清空：预热时帧排在 [f2k][f2k+1]，回答时变成 [f2k+1][f2k+2]，同一帧换了位置，预热的 KV 用不上（第 4 节）",
     "预热的 KV 能被回答命中", f"每次新算约 632 → 约 {r0(IW.get('new'))} token；视频流原生 {XN['vo_vws']} → 最终 + 预热 {X[(VOF, 'vws+W')]} ms", "session.config.consume_frames", "2"],
    ["2", _cg + "视频流：可设帧前带几条历史（history_messages）", "上游固定带最近 2 轮问答，提示结构和其他接口不同", "与其他接口同样的提示 [指令] + [2 帧]，便于同口径比较", "（口径一致，不为提速）", "history_messages（默认 2）", "2"],
    ["3", _cg + "视频流：预热开关（prewarm）", "上游预热总开，测不了“不预热”", "对照组", "（对照用）", "prewarm（默认开）", "2"],
    ["4", _cg + "视频流：中途 session.update 换指令", "上游 session.config 只在开头收一次，中途换指令报 Unknown type", "只发新指令、不重发帧", "换上新指令后第 1 次就按新指令答（第 14 节）", "消息 session.update", "2"],
    ["5", _cg + "realtime：截断关闭时只渲染一遍（single_render）", "上游每次回答渲染两遍提示：第一遍只为算长度决定截断", "少一遍渲染", f"realtime 不预热 原生 {XN['vo_rt']} → {u(VOF_OLD, 'rt')} ms（12-17）", "session.update 扩展字段 single_render", "2"],
    ["6", _cg + "realtime：图像条目一到就预热（prewarm）", "上游 realtime 没有预热，回答时 2 帧都要现算", "较早那帧提前算好", f"realtime 不预热 {u(VOF, 'rt')} → 预热 {u(VOF, 'rt+W')} ms", "prewarm", "2"],
    ["7", _cg + "realtime：图像条目到达即在线程里解码，预热与回答共用处理缓存（decode_on_arrival）", "上游回答时才解码、过图像处理器；预热用另一份处理缓存，回答时 2 张图都重做", "和视频流一样，回答时图已是 PIL、处理结果命中",
     "计时版 −10 ms（第 7 节）", "decode_on_arrival", "5"],
    ["8", _cg + "realtime：回送条目不带图片数据（slim_echo）", "上游每个图像条目回送 item.added + item.done 各一份整图（约 100 KB）", "提问不再排在大消息后面", "7、8 合计计时版 −10 ms（第 7 节）", "slim_echo", "5"],
    ["9", _cg + "realtime：会话大小检查用缓存的条目大小（size_cache）", "上游每插入一条都把整段会话连图序列化一遍（2 张图约 4 ms / 次）", "去掉重复序列化，结果逐字节相同", "（同上）", "size_cache", "5"],
    ["10", _cg + "关闭 WebSocket 压缩（启动参数，上游已有）", "上游默认压缩每条消息；M* 的 WebSocket 不压缩，两边口径不一致", "与 M* 口径一致；去掉压缩大消息的时间", "计时版 realtime −14 ms、视频流 −4 ms（第 7 节）", "--disable-websocket-compression", "5"],
    ["11", _cg + "RTX 5880 的 MoE 分块表", "上游没有这张卡的表", "MoE 用调过的分块", "单步 prefill 0–3 ms（13.2）", "VLLM_TUNED_CONFIG_FOLDER=configs/vllm_tuned", "3"],
]))
add(f'<div class="small">“轮次”：2 = 第二轮（12-16），3 = 第三轮（12-17），5 = 本轮（12-21）。会话层代码 3 个文件：video_stream_base.py、realtime/connection.py、realtime/session.py；BAGEL 一个提示多张图的补丁（bagel.py）本场景不用，不计入。'
    f'改动前后 realtime + 预热（计时版，很长指令）{r0(_r6[1])} → {r0(_r6[0])} ms。补丁：patches/g6final/vllm-omni-v0.34.0-final6.patch。</div>')
add('<div class="small">试过未采用（M*）：FlashInfer 的融合 allreduce（不支持 sm_89；其 PCIe IPC 实现可用，第四轮采用）、对称内存 one-shot allreduce（CUDA 图里未生效）。</div>')

# ---------------------------------------------------------------- 7. realtime 改动（原第 8 节，改完后挪到这里）
add(h2("s7", "7. vLLM-Omni realtime：改了什么、为什么、效果"))
R6 = load_json(f"{SRC['rt6diag']}/vo-final6-nocomp/iface2.json")   # 计时版，压缩关
R6C = load_json(f"{SRC['rt6diag']}/vo-final6-comp/iface2.json")    # 计时版，压缩开
if R6 and R6C:
    _b, _bn, _d, _f, _v, _vc = R6C["rt+W5"], R6["rt+W5"], R6["rt+Wdec"], R6["rt+W"], R6["vws+W"], R6C["vws+W"]
    add('<div class="callout"><ul>'
        f'<li>改动前（只有第一版的 realtime 补丁：单遍渲染 + 预热；WebSocket 压缩开），同一服务上 realtime + 预热 <b>{_b["ttft"]:.0f}</b> ms，视频流 + 预热 {_vc["ttft"]:.0f} ms，差 {_b["ttft"] - _vc["ttft"]:.0f} ms。</li>'
        f'<li>改了 3 处会话层代码、关掉 WebSocket 压缩之后：realtime + 预热 <b>{_f["ttft"]:.0f}</b> ms，视频流 + 预热 {_v["ttft"]:.0f} ms，<b>只差 {_f["ttft"] - _v["ttft"]:.0f} ms</b>。</li>'
        f'<li>引擎里那一段（调度 → 首 token）前后都是约 {_f["sched->first"]:.0f} ms，新算的 token 都是约 {_f["new_tokens"]:.0f}：<b>省下的全部在进引擎之前</b>，引擎、模型没动。</li>'
        f'<li>计时版：单路、很长指令、vLLM-Omni 2 卡，每格 3 个会话、{_f["n"]} 次回答的中位数，全部答对。会话层临时加时间戳，测完已还原。</li>'
        + (f'<li>正式数据（不带计时代码，短 / 长 / 很长指令，2 卡）：realtime + 预热 {" / ".join(str(u(VOF_OLD, "rt+W", i)) for i in INSTRS)} → <b>{" / ".join(str(u(VOF, "rt+W", i)) for i in INSTRS)}</b> ms；'
           f'视频流 + 预热 {" / ".join(str(u(VOF_OLD, "vws+W", i)) for i in INSTRS)} → {" / ".join(str(u(VOF, "vws+W", i)) for i in INSTRS)} ms（视频流只受关压缩影响，正式数据里在波动范围内）。第 8 节。</li>' if all(u(VOF, "rt+W", i) for i in INSTRS) else "")
        + '</ul></div>')
    add(fig(FI.vws_rt_svg([("改动前（压缩开）", _b), ("① 关 WebSocket 压缩", _bn), ("② + 图像条目到达即解码", _d), ("③ + 回送不带图、历史大小缓存 = 最终", _f),
                           ("参照：视频流 + 预热（压缩关）", _v)]),
            "逐项叠加，每一行比上一行多一项改动。各段含义见下表。",
            f"{SRC['rt6diag']}/vo-final6-comp、vo-final6-nocomp（diag.log、server/shim.log；scripts/probes/g6_vo_iface2.py；临时计时代码 results/g6-rt6/diag-full.diff）"))
    _rw = lambda k: (f"{_b[k]:.1f} → {_f[k]:.1f}")
    add(table(["改动（会话字段 / 启动参数）", "原来的问题（上游代码）", "改成什么", "首 token 省多少", "落在哪一段（改动前 → 最终，ms）"], [
        ["① 关 WebSocket 压缩<br><code>--disable-websocket-compression</code>（上游已有的启动参数，不改代码）",
         "上游默认按 permessage-deflate 压缩每条消息；realtime 每个图像条目要回送两份整图，单独压一份约 3.7 ms。M* 的 WebSocket 不压缩",
         "服务启动时关掉；视频流、realtime 同时生效", f"realtime {_b['ttft'] - _bn['ttft']:.0f} ms；视频流 {_vc['ttft'] - _v['ttft']:.0f} ms",
         f"提问发出 → 会话层读到：{_b['send->recv']:.1f} → {_bn['send->recv']:.1f}"],
        ["② 图像条目到达即解码<br><code>decode_on_arrival</code>",
         "图到回答时才从 base64 解码、过图像处理器；预热用的是另一份处理缓存（skip_mm_cache），回答时 2 张图都要重做，像素也要再传给引擎一次",
         "条目一到就在线程里解成 PIL，uuid = md5（与视频流相同）；解码完再预热；预热与回答共用处理缓存，预热被取消时仍先把请求交给引擎再中止，缓存两端保持一致",
         f"{_bn['ttft'] - _d['ttft']:.0f} ms", f"渲染 {_bn['ready->built']:.1f} → {_d['ready->built']:.1f}（另加等解码 {_d['cancel->ready']:.1f}）；进调度 {_bn['gen->sched']:.1f} → {_d['gen->sched']:.1f}"],
        ["③ 回送不带图<br><code>slim_echo</code>",
         "conversation.item.added / done 把整条消息原样回送，图像条目各带一份整图（客户端本来就有这张图）",
         "回送只带 id、类型等，不带图片数据（retrieve 仍返回完整条目）", f"③④ 合计 {_d['ttft'] - _f['ttft']:.0f} ms",
         f"一个图像条目从读到 → 回送完：{_bn.get('item_rx->echoed', 0):.1f} → {_f.get('item_rx->echoed', 0):.1f}"],
        ["④ 会话大小检查用缓存<br><code>size_cache</code>",
         "每插入一条（图像条目、模型的回答条目）都把整段会话连图序列化一遍来量大小（上限 64 MB）：2 张图时每次约 4 ms，一次回答两次",
         "每条用户条目的大小只算一次，总数 = 各条之和 + 逗号 + 括号，和原来逐字节相同（单测 240890 = 240890）", "（同上）",
         f"回答条目入会话（交给引擎前）：{_bn['built->gen']:.1f} → {_f['built->gen']:.1f}"],
    ]))
    add(fig(FI.seq_vo_rt_before(_b), "改动前，提问那一秒在会话层里发生的事（红色是后来改掉的开销）。改动后的完整流程见 3.3。", f"{SRC['rt6diag']}/vo-final6-comp（rt+W5）"))
    add(excerpt(f"{VO_SRC}/realtime/connection.py", "def _mm_decode_item(self, item: Any) -> None:", 22, hl=("asyncio.to_thread", "_mm_maybe_warm"), title="② 条目一到就在线程里解码"))
    add(excerpt(f"{VO_SRC}/realtime/connection.py", "def _mm_maybe_warm(self) -> None:", 30, hl=("_mm_answer_pending", "_mm_pending(items)", "last = items[-1]"), title="② 预热的触发条件（同视频流）"))
    add(excerpt(f"{VO_SRC}/realtime/connection.py", "async def _mm_warm(self, items: list[Any], sig: tuple[str, ...]) -> None:", 26, hl=("asyncio.shield(render)", "stop_after_submit=True"), title="② 预热被取消时仍先提交、再中止"))
    add(excerpt(f"{VO_SRC}/realtime/connection.py", "if self._mm_slim_echo and item_data.get(\"content\"):", 7, hl=("image_url",), title="③ 回送不带图"))
    add(excerpt(f"{VO_SRC}/realtime/session.py", "def _mm_item_size(self, item: types.ConversationItem) -> int:", 26, hl=("self._mm_sizes.get", "return 2 + sum"), title="④ 会话大小按条目缓存"))
    add('<div class="grid"><div class="card"><h4>还差的约 ' + f'{_f["ttft"] - _v["ttft"]:.0f}' + ' ms 在哪</h4><ul>'
        f'<li>提问发出 → 会话层读到：realtime {_f["send->recv"]:.1f}、视频流 {_v["send->recv"]:.1f} ms。realtime 的会话层逐条处理消息，最后那帧的条目要先解析一条约 100 KB 的 JSON、量一次大小（约 {_f.get("item_rx->echoed", 0):.0f} ms），提问排在它后面；视频流有单独的接收任务，帧只回一条几十字节的 ack。</li>'
        f'<li>交给引擎前：realtime 还要发 response.created 等三条事件，{_f["built->gen"]:.1f} 对 {_v["built->gen"]:.1f} ms。</li>'
        '<li>再往下省要改协议实现（条目改由单独的接收任务处理），属于会话层重构，没有做。</li></ul></div>'
        '<div class="card"><h4>默认值与兼容</h4><ul>'
        '<li>三项都是 session.update 里的扩展字段，默认关 = 上游行为；上游解析会话事件时会丢掉未知字段，所以从原始 JSON 读。</li>'
        '<li>回送不带图只影响 conversation.item.added / done；OpenAI 协议的这两个事件用于告诉客户端条目已入会话、排在哪条之后，本测试客户端不读其中的图。</li>'
        '<li>图像条目若是网址而不是 data URL，仍按上游的路径在渲染时取。</li>'
        '<li>验证：ruff 通过；会话大小两种算法逐字节相同；4 个臂 × 3 个会话 × 20 次回答全部答对。没有跑上游单元测试。</li></ul></div></div>')
else:
    add('<div class="warn">待测</div>')


# ================================================================== 四 结果与原因
add('<div id="p4"></div>' + part("四", "单路：结果与原因"))
add(h2("s8", "8. 单路结果"))
cats = ["视频流\n不预热", "视频流\n预热", "realtime\n不预热", "realtime\n预热", "聊天接口"]
modes = ["vws", "vws+W", "rt", "rt+W", "chat-sys"]
ser = [("M* 原生·2 卡", "#c9ddd9", [None, None, None, None, u(MSN, "chat-sys")]),
       (LAB2, COL2, [u(M2, m) for m in modes]),
       (LABT2, COLT2, [u(MT2, m) for m in modes]),
       (LAB3, MS, [u(MSF, m) for m in modes]),
       ("vLLM-Omni 原生·2 卡", VO_PALE, [None, u(VON, "vws"), u(VON, "rt"), None, u(VON, "chat-sys")]),
       ("vLLM-Omni 最终·2 卡", VO, [u(VOF, m) for m in modes])]
add(fig(grouped(cats, ser, width=1060, height=360, ylabel="稳态首 token 中位数（ms），很长指令"),
        "“–”= 该状态没有这个接口 / 做法。vLLM-Omni 原生视频流的预热总开，放在“预热”一格。M* 最终·2 卡 = 编码与 Thinker 合成一个节点；两节点·2 卡 = 合并之前（对照）；两节点·3 卡 = 不合并、编码器独占第 3 卡。"
        "M* 这三种同日依次测（12-22）；vLLM-Omni 最终为改 realtime 后（12-21，关 WebSocket 压缩）；两边原生为 12-17。M* 原生的第 3 张卡只放不用的 Talker，计算在 2 张卡上。",
        f"{SRC['single']}/*/records.jsonl（原生）、{SRC['final7']}/*/records.jsonl（M* 最终与对照）、{SRC['rt6']}/vo-final6/records.jsonl（vLLM-Omni 最终）"))
_rows = []
for instr in INSTRS:
    for lab, m in [("视频流 不预热", "vws"), ("视频流 预热", "vws+W"), ("realtime 不预热", "rt"), ("realtime 预热", "rt+W"), ("聊天接口", "chat-sys")]:
        msn = cell(MSN, m, instr) if m == "chat-sys" else "–"
        von = cell(VON, {"vws+W": "vws"}.get(m, m), instr) if m in ("vws+W", "rt", "chat-sys") else "–"
        _rows.append([INSTR_LAB[instr] if lab.startswith("视频流 不") else "", lab, msn, cell(M2, m, instr, bold=True), cell(MT2, m, instr),
                      cell(MSF, m, instr), von, cell(VOF_OLD, m, instr),
                      cell(VOF, m, instr, bold=True), sgn(diff(u(M2, m, instr), u(VOF, m, instr))), sgn(diff(u(MSF, m, instr), u(VOF, m, instr)))])
add('<details><summary>三种指令长度的全部数字（点开）</summary>' + table(["指令", "接口 / 做法", "M* 原生·2 卡", "M* 最终·2 卡（合并节点）", "M* 两节点·2 卡（对照）", "M* 两节点·3 卡", "vLLM-Omni 原生·2 卡", "vLLM-Omni 改 realtime 前·2 卡（12-17）", "vLLM-Omni 最终·2 卡", "M* 最终·2 卡 − vLLM", "M* 3 卡 − vLLM"], _rows) + '</details>')
_n7 = nanswers(U, lambda k: k[0] in (M2, MT2, MSF))
_ok7 = sum(v["ok"] for k, v in U.items() if k[0] in (M2, MT2, MSF))
add(f'<p class="small">每格 3 个会话 × 20 次回答，去掉每会话第一次。M* 三种部署共 {_n7} 次回答，答对 {_ok7}；vLLM-Omni 最终 {nanswers(U, lambda k: k[0] == VOF)} 次。'
    'M* 与 vLLM-Omni 不是同一天测的（12-22 对 12-21）；同一份 M* 代码隔天重测相差 ≤ 6 ms（10.3、10.4）。</p>')
_dm = lambda a, b: [x for x in (diff(u(a, m, i), u(b, m, i)) for m in modes for i in INSTRS) if x is not None]
_rg = lambda v: (f"{min(v):+d} 至 {max(v):+d}" if v else "待测")
add('<div class="grid">'
    f'<div class="card"><h4>同一接口上两边谁快（很长指令，各 2 卡）</h4><ul><li>视频流 + 预热：M* {nz(u(M2, "vws+W"))}，vLLM-Omni {nz(u(VOF, "vws+W"))} ms。</li>'
    f'<li>realtime + 预热：M* {nz(u(M2, "rt+W"))}，vLLM-Omni {nz(u(VOF, "rt+W"))} ms（vLLM-Omni 改 realtime 前 {nz(u(VOF_OLD, "rt+W"))} ms，第 7 节）。</li>'
    f'<li>聊天：M* {nz(u(M2, "chat-sys"))}，vLLM-Omni {nz(u(VOF, "chat-sys"))} ms。</li>'
    '<li>注意：这组很长指令正好让 M* 少补齐（10.4）。换别的指令长度，M* 预热后的数最多可能慢约 7 ms，视频流 + 预热两边就基本持平。</li>'
    f'<li>预热两边都省约一帧：M* {nz(dd(u(M2, "vws"), u(M2, "vws+W")))}、vLLM-Omni {nz(dd(u(VOF, "vws"), u(VOF, "vws+W")))} ms（第 9 节）。</li></ul></div>'
    f'<div class="card"><h4>M* 三种部署（同日，15 格）</h4><ul>'
    f'<li>合并节点 − 两节点（同为 2 卡）：{_rg(_dm(M2, MT2))} ms。合并后少了编码器 → Thinker 的交接（13.4、13.5）。</li>'
    f'<li>3 卡 − 合并节点·2 卡：{_rg(_dm(MSF, M2))} ms。单路时编码器独占一卡没有收益，还多一次跨进程交接；3 卡的收益在多路同时到达（第 11 节）。</li>'
    f'<li>指令长度的影响（视频流 + 预热，M* − vLLM-Omni）：短 {nz(sgn(diff(u(M2, "vws+W", "short"), u(VOF, "vws+W", "short"))))}、长 {nz(sgn(diff(u(M2, "vws+W", "long"), u(VOF, "vws+W", "long"))))}、很长 {nz(sgn(diff(u(M2, "vws+W"), u(VOF, "vws+W"))))} ms。'
    'vLLM-Omni 每次回答都重新渲染整段指令，指令短时它的前端只要约 37 ms，很长时 51 ms；M* 的前端约 38–42 ms，不随指令变（nsys，10.1）。这是指令越长对 M* 越有利的部分。很长指令这一格另有约 7 ms 来自这组指令正好少补齐，与指令长度无关（10.4）。</li></ul></div>'
    '</div>')

# ---------------------------------------------------------------- 9. 时间构成
add(h2("s9", "9. 预热后首 token 的时间构成"))
add(qa("<b>预热只移走较早一帧的计算；剩余时间以与帧数无关的固定部分为主</b>",
       "每帧约 40 ms 是“多算一帧”的增量。只算一帧时，仍有一笔与帧数无关的固定部分：收消息、拼提示、调度、MoE 层的权重读取、两卡同步、首 token 回传。"))
add('<div class="grid"><div class="card"><h4>“MoE 读权重”指什么</h4><ul>'
    '<li>权重在启动时已加载进<b>显存</b>，之后常驻，不再从磁盘读。</li>'
    '<li>GPU 的计算单元不能直接在显存上算：每次前向，每一层都要把用到的权重从显存搬进片上（寄存器 / 共享内存）再做乘法。这一步受显存带宽限制。</li>'
    '<li>Qwen3-Omni Thinker 每层 128 个专家，每个 token 选 8 个。约 300 个新 token 共选约 2400 次，128 个专家几乎每个都被选中，所以每层的全部专家权重都要搬一遍：每卡约 29 GB。</li>'
    '<li>960 GB/s 下搬一遍约 30 ms；同样 300 token 的乘法按峰值算力只需约 10 ms，所以这段由带宽决定，与新 token 多少关系不大（下图：token 翻倍只多几毫秒）。</li></ul>'
    '<p class="small">来源：模型 config.json（num_experts 128、num_experts_per_tok 8、moe_intermediate_size 768、48 层）；nsys 的 fused_moe 核时间。乘法计算量按 300 token × 约 30 亿激活参数 × 2 FLOP、两卡分摊、按峰值算力估算。</p></div>'
    '<div class="card"><h4>能否再降</h4><ul><li>同一次前向里多算 token 几乎不增加这 30 ms：多路请求合批时这笔是分摊的（第 11 节）。</li>'
    '<li>单路要降只能减少搬运量：更低精度的权重（FP8 约减半，未测，需评估精度），或更多卡分摊（TP4）。</li></ul></div></div>')
P6 = {k: (ph6(t, True), ph6(t, False)) for k, t in ((M2, "ms-fused"), (MT2, "ms-enc0"), (MSF, "ms-3c"))}
if all(_fx[v][0] is not None for v in (M2, VOF)):
    add(fig(F.ttft_model_svg([("M* 最终·2 卡 · 预热（现算 1 帧）", _fx[M2][1], _fx[M2][0], 1), ("M* 最终·2 卡 · 不预热（现算 2 帧）", _fx[M2][1], _fx[M2][0], 2),
                              ("vLLM-Omni 最终·2 卡 · 预热", _fx[VOF][1], _fx[VOF][0], 1), ("vLLM-Omni 最终·2 卡 · 不预热", _fx[VOF][1], _fx[VOF][0], 2)]),
            "“每帧”= 不预热 − 预热；“固定”= 预热 − 每帧。", "第 8 节视频流、很长指令的稳态中位数"))
_cs = F.composition_svg([("M* 最终·2 卡 · 预热", P6[M2][0]), ("M* 最终·2 卡 · 不预热", P6[M2][1]), ("vLLM-Omni 最终·2 卡 · 预热", F_VO_W), ("vLLM-Omni 最终·2 卡 · 不预热", F_VO_N)])
if _cs:
    add(fig(_cs, f"nsys 逐段（很长指令、视频流）：M* 每行 {P6[M2][0]['n']} 次回答中位数（12-22），vLLM-Omni 9 次（12-17）。预热省下的：视觉编码少一帧、Thinker 少一半 token；MoE 几乎不变。",
            f"{SRC['nsys_r6']}/phases.json（M*）、{SRC['nsys_final']}/phases.json（vLLM-Omni）；scripts/probes/nsys_turns.py、nsys_phases.py"))
_floor = 3 * 2048 * 768 * 128 * 48 * 2 / 2 / 960e9 * 1000
_mf = [(lab, p["thk_moe"], c) for lab, p, c in (("M* 最终·2 卡 · 预热（约 300 token）", P6[M2][0], MS), ("M* 最终·2 卡 · 不预热（约 600 token）", P6[M2][1], MS_PALE),
                                                ("vLLM-Omni 2 卡 · 预热", F_VO_W, VO), ("vLLM-Omni 2 卡 · 不预热", F_VO_N, VO_PALE)) if p]
if _mf:
    add(fig(F.moe_floor_svg(_mf, _floor),
            f"48 层 × 128 专家 × 3 个 2048×768 矩阵 ≈ 290 亿参数 = 58 GB（bf16），TP2 每卡 29 GB；几百个 token 时所有专家都会被用到，权重要整个读一遍；"
            f"RTX 5880 显存带宽 960 GB/s → 约 {_floor:.0f} ms。token 翻倍只多几毫秒：这块是带宽下限，两边一样。", "模型 config.json；nsys 的 fused_moe 核时间"))

# ---------------------------------------------------------------- 10. nsys
add(h2("s10", "10. GPU 时间线与 M* 各轮优化"))
add('<div class="callout">报告里 M* 的数据都是<b>最终版</b>（第六轮代码：第四轮的 A1、A2 + 合并节点开关），只有 10.2、10.3 的前后对照和 13.2 的单步代价是各轮当时的版本，表里标明。'
    'vLLM-Omni 的 nsys 采自改 realtime 之前（视频流接口，WebSocket 压缩还开着；关压缩对视频流约 −4 ms，第 7 节），GPU 上的部分不受影响。</div>')
add(table(["数据（报告里的位置）", "M* 版本与部署", "测于"], [
    ["单路结果（第 1、8 节）", "最终版：合并节点·2 卡、两节点·2 卡（对照）、两节点·3 卡，同日依次", "12-22"],
    ["多路（第 11 节）", "最终·2 卡（合并节点）12-22；两节点·2 卡与 3 卡为同一份 A1、A2 代码 12-21（12-22 同日重测两节点·2 卡，相差 ≤ 5 ms，13.5）", "12-21、12-22"],
    ["nsys 分段（第 9 节、10.1、13.1）、交接逐段（13.4）、合并节点与 walk 开销（13.5）", "最终版三种部署，同日依次", "12-22"],
    ["换指令（第 14 节）", "最终·2 卡、两节点·3 卡；vLLM-Omni 为 12-17 的最终版", "12-22"],
    ["10.2 第三轮配置优化、13.2 单步 prefill 代价", "第三轮最终（3 卡，NCCL allreduce）", "12-17"],
    ["10.3 第四轮前后对照", "第三轮 → 只加 A1 → A1 + A2 → 两节点·2 卡", "12-18 同日"],
]))
add("<h3>10.1 从提问到首 token：GPU 在哪段时间算什么</h3>")
_tl = []
for lab, p, note in [("M* 最终·2 卡（合并节点）· 预热", P6[M2][0], "2 卡"), ("M* 两节点·2 卡 · 预热", P6[MT2][0], "2 卡"), ("M* 两节点·3 卡 · 预热", P6[MSF][0], "3 卡"),
                     ("vLLM-Omni 最终·2 卡 · 预热", F_VO_W, "2 卡"), ("M* 最终·2 卡 · 不预热", P6[M2][1], "2 卡"), ("vLLM-Omni 最终·2 卡 · 不预热", F_VO_N, "2 卡")]:
    if p:
        a = p["front"]; b = a + p["enc"]; c = b + p["gap"]
        _tl.append((lab, [("front", 0, a), ("enc", a, b), ("gap", b, c), ("thk", c, c + p["thk"])], note))
if _tl:
    add(fig(F.timeline_svg(_tl, title="从提问到首 token：GPU 在哪段时间算什么"),
            "nsys 2026.6.1 采集每个核函数（含 CUDA 图内部），按客户端提问时刻对齐。黄色段 GPU 空闲：两个节点之间的交接；合并节点后只剩约 1 ms，vLLM-Omni 没有这段。"
            "合并节点的编码不捕获 CUDA 图、逐帧从 CPU 发射，编码段里 GPU 有空隙（段长约 21 ms，其中忙约 13 ms）。",
            f"{SRC['nsys_r6']}/（M*，12-22）、{SRC['nsys_final']}/vllm-omni（vLLM-Omni，12-17）；scripts/probes/nsys_turns.py、nsys_phases.py"))


def _phrow(lab, p):
    if not p:
        return [lab] + ["待测"] * 7
    return [lab, f"{p['front']:.0f}", f"{p['enc']:.0f}", f"{p['gap']:.1f}", f"{p['thk']:.0f}", f"{p['thk_moe']:.0f}", f"{p['thk_allreduce']:.0f}", f"<b>{p['ttft']:.0f}</b>"]


add('<details><summary>逐段数字（点开）</summary>' + table(["很长指令（ms）", "提问→GPU", "视觉编码", "交接", "Thinker", "其中 MoE", "其中 allreduce", "首 token"], [
    _phrow("M* 最终·2 卡（合并节点）· 预热", P6[M2][0]), _phrow("M* 两节点·2 卡 · 预热", P6[MT2][0]), _phrow("M* 两节点·3 卡 · 预热", P6[MSF][0]), _phrow("vLLM-Omni 最终·2 卡 · 预热", F_VO_W),
    _phrow("M* 最终·2 卡 · 不预热", P6[M2][1]), _phrow("M* 两节点·2 卡 · 不预热", P6[MT2][1]), _phrow("M* 两节点·3 卡 · 不预热", P6[MSF][1]), _phrow("vLLM-Omni 最终·2 卡 · 不预热", F_VO_N)])
    + f'<p class="small">M* 每行 {P6[M2][0]["n"]} 次回答，nsys 采集下首 token 比正式测量高几毫秒。</p></details>')
_p2, _pt, _p3 = P6[M2][0], P6[MT2][0], P6[MSF][0]
if _p2 and _pt and _p3 and F_VO_W:
    add('<div class="grid">'
        f'<div class="card"><h4>M* 快在前端</h4><p>提问 → GPU 开始：M* 最终·2 卡 {_p2["front"]:.0f}，vLLM-Omni {F_VO_W["front"]:.0f} ms（预热、很长指令）。M* 是 Rust 前端 + 独立 data worker，指令分词走缓存；vLLM-Omni 在 API 进程里每次重新渲染整段指令、跑 HF 处理器。</p></div>'
        f'<div class="card"><h4>两个节点时慢在交接，合并后没有了</h4><p>编码完 → Thinker 开始的 GPU 空等：两节点·2 卡 {_pt["gap"]:.1f}、3 卡 {_p3["gap"]:.1f}、合并节点 {_p2["gap"]:.1f}、vLLM-Omni {F_VO_W["gap"]:.1f} ms。'
        f'编码完 → 首 token：M* 最终·2 卡 {_p2["gap"] + _p2["thk"]:.0f}，vLLM-Omni {F_VO_W["gap"] + F_VO_W["thk"]:.0f} ms。两节点时空等由什么构成、为什么同一个 walk 里也有，见 13.4。</p></div></div>')
if F_POW2_W and F_MS_W:
    add("<h3>10.2 第三轮的配置优化各省多少（档位、编码器挪卡）</h3>")
    _sg = lambda p: [round(p["front"]), round(p["enc"]), round(p["gap"] + p["thk"]), round(p["ttft"])]
    add(fig(grouped(["提问 → GPU 开始", "视觉编码", "编码完 → 首 token", "首 token"], [("M* 上游档位 + 编码器同卡·3 卡", MS_PALE, _sg(F_POW2_W)), ("M* 第三轮最终版·3 卡", MS, _sg(F_MS_W))],
                    width=900, height=300, ylabel="nsys 中位数（ms），预热、很长指令"),
            "本轮 M* 的配置优化各省多少：档位贴步长、编码器挪卡后，编码 1200 patch 不再补到 2048，Thinker 312 token 不再补到 512；前端少了指令分词。",
            f"{SRC['nsys']}/ms-pow2、{SRC['nsys_final']}/ms-final"))
_ab = {k: u(k, "vws+W", D=AB) for k in ("M* 最终", "M* 最终(NCCL)", "M* 最终(同步存编码)", "vLLM-Omni 最终")}
_abr = [(lab, v, c) for lab, v, c in (("NCCL allreduce + 异步存编码（= 最终版配置）", _ab["M* 最终(NCCL)"], MS), ("one-shot allreduce + 异步存编码", _ab["M* 最终"], MS_PALE),
                                      ("one-shot allreduce + 同步存编码", _ab["M* 最终(同步存编码)"], MS_PALE), ("vLLM-Omni 最终·2 卡（改 realtime 前）", _ab["vLLM-Omni 最终"], VO)) if v]
if _abr:
    add('<details><summary>两项没有效果的小改动（点开）</summary>' + fig(S.hbars(_abr, width=900, label_w=340, vmax=160),
        "M* 三行都是 3 卡。端到端都在服务实例间波动（约 ±5 ms）以内；one-shot allreduce 在 CUDA 图里没生效，最终版不用。", f"{SRC['ab']}（同一天，分词缓存之前；视频流 + 预热，很长指令）") + '</details>')

# ---------------------------------------------------------------- 10.3 第四轮
R4 = [("M* 最终", "M* 第三轮最终·3 卡（同日重测）", S.PALE_MS), ("M* 最终+PCIe allreduce", "+ PCIe allreduce·3 卡", "#7fb8b1"),
      ("M* 最终+PCIe allreduce+主机算位置", "+ 主机算位置·3 卡", MS),
      ("M* 卡数对等版（编码器同卡+PCIe allreduce+主机算位置）", "同上、编码器同卡·2 卡", "#134e4a")]
R4 = [(k, lab, c) for k, lab, c in R4 if any(HO.get((k, "vws+W", i)) for i in INSTRS)]
r4 = lambda k, m, i: (HO.get((k, m, i)) or {}).get("steady")
if R4:
    add("<h3>10.3 第四轮：allreduce 与交接（2026-12-18）</h3>")
    _v0, _v2 = "M* 最终", "M* 最终+PCIe allreduce+主机算位置"
    _d = [diff(r4(_v2, "vws+W", i), r4(_v0, "vws+W", i)) for i in INSTRS]
    add('<div class="callout"><ul>'
        f'<li>两项改动合计，视频流 + 预热短 / 长 / 很长指令 <b>{" / ".join(sgn(x) for x in _d)} ms</b>，其余接口同向；每格 3 个会话 × 19 次回答，全部答对。</li>'
        f'<li>很长指令下 M* 3 卡 {r4(_v2, "vws+W", "xlong")} ms，vLLM-Omni 2 卡 {nz(u(VOF, "vws+W"))} ms；短、长指令差 '
        f'{diff(r4(_v2, "vws+W", "short"), u(VOF, "vws+W", "short"))} / {diff(r4(_v2, "vws+W", "long"), u(VOF, "vws+W", "long"))} ms。</li>'
        '<li>同一组卡（0、1、6）依次跑，不与其他 M* 服务同时跑；第一组是同日重测的最终版，作基线。</li></ul></div>')
    add(fig(grouped([INSTR_LAB[i].replace("（", "\n（") for i in INSTRS],
                    [(lab, c, [r4(k, "vws+W", i) for i in INSTRS]) for k, lab, c in R4] + [("vLLM-Omni 最终·2 卡", VO, [u(VOF, "vws+W", i) for i in INSTRS])],
                    width=1060, height=340, ylabel="视频流 + 预热，稳态首 token 中位数（ms）"),
            "M* 依次叠加改动（12-18，同日、同卡）。vLLM-Omni 为第 8 节的最终版数据（12-21）。最后一组 M*：编码器与 Thinker rank 0 同卡，只在 2 张卡上计算。",
            f"{SRC['handoff']}/*/records.jsonl；{SRC['rt6']}/vo-final6/records.jsonl"))
    _modes = [("视频流 + 预热", "vws+W"), ("realtime + 预热", "rt+W"), ("视频流 不预热", "vws"), ("聊天接口", "chat-sys")]
    _rows = []
    for i in INSTRS:
        for lab, m in _modes:
            _rows.append([INSTR_LAB[i] if m == "vws+W" else "", lab] + [r4(k, m, i) if r4(k, m, i) is not None else "—" for k, _, _ in R4]
                         + [u(VOF, m, i) if u(VOF, m, i) is not None else "—"])
    add('<details><summary>全部接口的数字（点开）</summary>' + table(["指令", "接口", *[lab for _, lab, _ in R4], "vLLM-Omni 最终·2 卡"], _rows) + '</details>')
    AR = load_json(SRC["arbench"])
    if AR:
        _tk = [128, 256, 320, 512, 768, 1024]
        add('<div class="grid"><div class="card"><h4>A1：Thinker 的 allreduce 换成 PCIe 专用实现</h4><ul>'
            '<li>RTX 5880 两卡之间只有 PCIe。M* 原来用 NCCL；vLLM-Omni 用自带的点对点 allreduce，nsys 里每次回答 Thinker 的 allreduce 约 8 ms，M* 约 12–18 ms。</li>'
            '<li>改用 FlashInfer 0.7.2 自带的 PCIe IPC allreduce，包成自定义算子，torch.compile 的前向和 CUDA 图里都生效（M* 原有的 one-shot 在编译后的前向里会退回 NCCL，这是第三轮没效果的原因）。</li>'
            f'<li>nsys（很长指令、预热）：Thinker 段里 allreduce 中位数 {F_MS_W["thk_allreduce"]:.1f} → 8.8 ms，vLLM-Omni {F_VO_W["thk_allreduce"]:.1f} ms。</li></ul>'
            f'<p class="small">代码：{MS_SRC}/mstar/distributed/all_reduce.py（PcieIpcAllReduce）；配置 configs/g6final/mstar_final_pcie.yaml；自测 scripts/probes/ar_pcie_backend_test.py</p></div>'
            '<div class="card"><h4>A2：分组图像行的位置在主机上一次算好</h4><ul>'
            '<li>预热后每次回答，Thinker 准备输入约 5 ms，主要是逐张图读网格（每张 3 次主机同步）和十几个小核函数。</li>'
            '<li>改为一次读出网格、在主机上算好所有图的位置、一次拷上 GPU；结果与原来逐位相同（200 组随机网格校验）。</li></ul>'
            f'<p class="small">代码：{MS_SRC}/mstar/model/qwen3_omni/submodules.py（_grouped_image_row，开关 MSTAR_A2=1）；补丁 patches/g6final/mstar-v0.3.0-round4.patch</p></div></div>')
        add(fig(grouped([f"{t} token" for t in _tk],
                        [("NCCL（M* 原来）", S.PALE_MS, [round(AR.get(f"nccl/{t}/graph", 0)) or None for t in _tk]),
                         ("vLLM 式点对点（eager）", VO_PALE, [round(AR.get(f"vllm_ar/{t}/eager", 0)) or None for t in _tk]),
                         ("FlashInfer PCIe IPC（A1）", MS, [round(AR.get(f"pcie_ipc/{t}/graph", 0)) or None for t in _tk])],
                        width=1000, height=300, unit="µs", ylabel="一次 allreduce（µs），TP2，消息 = token × 2048 × bf16"),
                "单独测一次 allreduce（CUDA 图回放；vLLM 式实现在图里要额外登记缓冲，只测了 eager）。Thinker 每次前向 96 次 allreduce（48 层 × 2），预热后约 320 token：每次回答约省 4 ms。结果与 NCCL 一致。",
                f"{SRC['arbench']}（scripts/probes/ar_bench.py，GPU 2、3）"))
    _e = "M* 卡数对等版（编码器同卡+PCIe allreduce+主机算位置）"
    _e0 = "M* 最终(编码器同卡)" + R3SUF
    add('<div class="grid"><div class="card"><h4>第四轮时的 2 卡：编码器与 Thinker rank 0 同卡（两节点）</h4><ul>'
        f'<li>第三轮最终版配置只把编码器挪回 rank 0：视频流 + 预热短 / 长 / 很长 {u(_e0, "vws+W", "short")} / {u(_e0, "vws+W", "long")} / {u(_e0, "vws+W")} ms，'
        f'同日 3 卡最终版 {r4(_v0, "vws+W", "short")} / {r4(_v0, "vws+W", "long")} / {r4(_v0, "vws+W", "xlong")} ms。短、长指令反而更快。</li>'
        + (f'<li>再加 A1、A2：{r4(_e, "vws+W", "short")} / {r4(_e, "vws+W", "long")} / {r4(_e, "vws+W", "xlong")} ms；vLLM-Omni（2 卡）{u(VOF, "vws+W", "short")} / {u(VOF, "vws+W", "long")} / {u(VOF, "vws+W")} ms。</li>' if r4(_e, "vws+W", "short") else "")
        + '<li>推断（未单独验证）：编码器和 Thinker rank 0 在同一进程，编码输出不用经共享内存交给 rank 0；代价是 rank 0 显存紧，部分 CUDA 图档位捕获不下（只挪编码器：Thinker 102 档中 22 档，都是 1024 token 或 batch 32；再加 A1、A2：视觉编码 8 档中 2 档），单路预热用的档都能捕获；3 路时同卡更慢（第 11 节：视频流 + 预热 176 对 135 ms）。</li></ul>'
        f'<p class="small">来源：{SRC["single"]}/ms-final-enc0、{SRC["handoff"]}/ms-final-enc0-a1a2；配置 configs/g6final/mstar_final_enc0.yaml、mstar_final_enc0_pcie.yaml；捕获失败见各自 server.log</p></div>'
        '<div class="card"><h4>第四轮之后还差在哪（短指令）</h4><ul>'
        '<li>很长指令下 M* 的前端比 vLLM-Omni 快约 16 ms（35 对 51 ms）。换成短指令，vLLM-Omni 要渲染的内容少，前端降到约 37 ms，和 M* 的 36 ms 持平，这项优势就没有了（nsys，results/g6-nsys-final、results/g6-nsys-short）。</li>'
        f'<li>剩下的是编码器 → Thinker 交接：GPU 空等 {nz(hmed("ms-enc0", "enc_gpu_e", "thk_gpu_s"))} ms（2 卡）/ {nz(hmed("ms-3c", "enc_gpu_e", "thk_gpu_s"))} ms（3 卡），28 次回答中位数，逐段见 13.4。A2 只省了拼行那一段的一部分。</li>'
        '<li>后来做了：编码与 Thinker 合成一个节点，交接几乎没有了（13.5）。</li></ul></div></div>')

# ---------------------------------------------------------------- 10.4 第六轮
add("<h3>10.4 第六轮：视觉编码与 Thinker 合成一个节点（2026-12-22）</h3>")
_c104 = [f"{INSTR_LAB[i].split('（')[0]}\n视频流+预热" for i in INSTRS] + [f"{INSTR_LAB[i].split('（')[0]}\n视频流不预热" for i in INSTRS]
_v104 = lambda v: [u(v, "vws+W", i) for i in INSTRS] + [u(v, "vws", i) for i in INSTRS]
add('<div class="callout"><ul>'
    f'<li><b>做了什么</b>：prefill_vision 原来是“编码器节点 → Thinker 节点”两步；改为只有 Thinker 一个节点，视觉编码在它准备输入时跑（两张 TP 卡各算一份，编码输出缓存照用）。只改模型的图定义和 Thinker 子模块，约 100 行，开关 MSTAR_FUSE_VISION=1。</li>'
    f'<li><b>为什么</b>：两节点时编码完到 Thinker 开始，GPU 空等 {nz(hmed("ms-enc0", "enc_gpu_e", "thk_gpu_s"))} ms（2 卡）/ {nz(hmed("ms-3c", "enc_gpu_e", "thk_gpu_s"))} ms（3 卡），全是主机上的登记、传输、调度和 plan（13.4）。合成一个节点后，这些和编码内核在 GPU 上同时进行，剩 {nz(hmed("ms-fused", "prep_gpu_e", "thk_gpu_s"))} ms。</li>'
    f'<li><b>效果</b>（同为 2 卡、同日 15 格）：合并节点 − 两节点 {_rg(_dm(M2, MT2))} ms，答对数不变。多路与代价见 13.5。</li></ul></div>')
add(fig(grouped(_c104, [(LABT2, COLT2, _v104(MT2)), (LAB2, COL2, _v104(M2)), (LAB3, MS, _v104(MSF)), ("vLLM-Omni 最终·2 卡", VO, _v104(VOF))], width=1060, height=330,
                ylabel="稳态首 token 中位数（ms）"),
        "M* 三种部署同日依次跑，每格 3 个会话 × 19 次回答；vLLM-Omni 为第 8 节的数（12-21）。realtime、聊天的数见第 8 节表。",
        f"{SRC['final7']}/*/records.jsonl（scripts/chain_g6_final7.sh 第 A 步）"))
AL = load_json(f"{SRC['align']}/summary.json")
_alc = lambda t, i: f"<b>{AL[t][i]['ttft_ms']:.0f}</b> / {AL[t][i]['fwd_ms']:.0f}"
add('<div class="callout"><p><b>预热后短、长指令反而比很长指令慢：原因是分页余数加档位补齐，不是指令长度</b>（12-23 改档位验证）</p><ul>'
    '<li>M* 的前缀缓存按 <b>128 token 一页</b>命中，不满一页的尾巴要重算；要算的 token 数再向上补到 CUDA 图的档位（…256、320、384、512…）。</li>'
    '<li>这组很长指令正好余得少：每次回答要算 312 token，补到 320。短、长指令要算 397 / 413 token，都补到 <b>512</b>。换一段别的指令，要算的量会在约 300 到 430 之间变。</li>'
    '<li>不预热时三种要算 653 / 669 / 696 token，同在 704 档，所以首 token 随指令变长略增，没有倒挂。</li>'
    '<li>vLLM-Omni 按 16 token 一块命中、不补档位，要算的量基本固定（短指令 333、很长指令 312 token）；它随指令变慢主要在前端渲染（10.1）。</li></ul></div>')
add(table(["合并节点·2 卡、视频流 + 预热：首 token / Thinker 前向（ms）", "短指令（要算 397）", "长指令（要算 413）", "很长指令（要算 312）"], [
    ["最终版档位（基线）：按 512 / 512 / 320 算", _alc("base", "short"), _alc("base", "long"), _alc("base", "xlong")],
    ["加 416、448 档：按 416 / 416 / 320 算", _alc("b416", "short"), _alc("b416", "long"), _alc("b416", "xlong")],
    ["去掉 320、384 档：按 512 / 512 / 512 算", _alc("no320", "short"), _alc("no320", "long"), _alc("no320", "xlong")]]))
add(f'<p class="small">加两个档位后短、长指令首 token 快 {AL["base"]["short"]["ttft_ms"] - AL["b416"]["short"]["ttft_ms"]:.0f} / {AL["base"]["long"]["ttft_ms"] - AL["b416"]["long"]["ttft_ms"]:.0f} ms；'
    f'让很长指令也补到 512，它就和短、长指令一样慢（{AL["no320"]["xlong"]["ttft_ms"]:.0f} 对 {AL["no320"]["short"]["ttft_ms"]:.0f} / {AL["no320"]["long"]["ttft_ms"]:.0f} ms）。'
    '三组同一天依次跑，每格 3 个会话 × 19 次回答，全部答对；这一天整体比 12-22 快 3–6 ms，只在三组之间比较。本报告其他数字仍是最终版档位（没有加这两档）。</p>'
    f'<p class="small">来源：{SRC["align"]}（scripts/chain_g6_align.sh，configs/g6final/mstar_fused_pcie_b416.yaml、_no320.yaml；scripts/probes/g6_align_summary.py）</p>')

# ================================================================== 五 多路
add('<div id="p5"></div>' + part("五", "多路摄像头", "几路会话连同一个服务：提问同时到和错开到，结果完全不同"))
add(h2("s11", "11. 多路：同时到达时谁先出、谁在等"))
PSYS = [(S2, COL2), (ST2, COLT2), (S3, MS), (SV, VO)]
PLAB = {S2: LAB2, ST2: LABT2, S3: LAB3, SV: "vLLM-Omni 最终·2 卡"}
PCFG = [("0", "1 路"), ("0_333_667", "3 路错开"), ("0_0", "2 路同步"), ("0_0_0", "3 路同步"), ("0_0_0_0", "4 路同步"), ("0_0_0_0_0_0", "6 路同步")]


def pm(sy, mo, cf, k="median"):
    v = (PHM.get((sy, mo, cf)) or {}).get(k)
    return round(v) if isinstance(v, (int, float)) else v


def prank(sy, mo, cf):
    return (PHM.get((sy, mo, cf)) or {}).get("rank") or []


MDG = load_json(f"{SRC['rt6multidiag']}/vo-final6/multidiag.json")
MST = load_json(f"{SRC['phase_stats']}/ms-final-enc0-r4/stats_rank.json")     # M* 两节点·2 卡
MST7 = load_json(f"{SRC['phase_stats']}/ms-fused-r4/stats_rank.json")         # M* 最终·2 卡（合并节点）
ASY = {}
_ad = P("results/g6-rt6-async", M, "vo-final6-async")
if os.path.isdir(_ad) and glob.glob(os.path.join(_ad, "rec-p*")):
    for _r in _phase_summarize(_ad, 4):
        ASY[(_r["mode"], _r["cfg"])] = _r
_last = lambda sy, cf: _px(sy, "vws+W", cf)
add('<div class="callout"><ul>'
    '<li><b>场景</b>：N 个摄像头，每路一条会话，每路都和单路完全一样（指令只发一次、每秒 2 帧、每秒问一次、很长指令、预热），连到同一个服务。多路只测了很长指令，这是 M* 补齐最少的情况（10.4）。'
    '<b>同步</b> = 所有路在同一时刻提问（客户端共用一个起点）；<b>错开</b> = 一秒内均匀错开（0 / 333 / 667 ms）。真实摄像头的相位是随机的，介于两者之间（随机相位没有测）。</li>'
    f'<li><b>错开时都等于各自的单路</b>（视频流 + 预热：M* 最终·2 卡 {nz(pm(S2, "vws+W", "0_333_667"))}、两节点·2 卡 {nz(pm(ST2, "vws+W", "0_333_667"))}、3 卡 {nz(pm(S3, "vws+W", "0_333_667"))}、vLLM-Omni 2 卡 {nz(pm(SV, "vws+W", "0_333_667"))} ms）：请求之间不重叠，谁也不等谁。</li>'
    f'<li><b>同步时差别来自“同时到的请求怎么排”</b>，不是单个请求谁算得快。3 路同步按到达先后各路的中位数：M* 最终·2 卡 {_prk(S2, "vws+W", "0_0_0")}，vLLM-Omni {_prk(SV, "vws+W", "0_0_0")}，M* 两节点·2 卡 {_prk(ST2, "vws+W", "0_0_0")} ms。'
    'vLLM-Omni 第一个单独算一步，其余的等这一步算完再并成一批；M* 两节点时一个接一个出；合并节点后第 2、3 个也几乎同时出（11.1）。</li>'
    + "".join(f'<li>{k} 路同步：中位数 M* 最终·2 卡 {nz(pm(S2, "vws+W", cf))}、vLLM-Omni {nz(pm(SV, "vws+W", cf))} ms，最慢的那个 {nz(_last(S2, cf))} 对 {nz(_last(SV, cf))} ms。</li>'
              for cf, k in (("0_0_0", 3), ("0_0_0_0_0_0", 6)))
    + (lambda ds: f'<li><b>第 3 张卡</b>（M* 编码器独占一卡）在 2 / 3 / 4 / 6 路同步时中位数比最终·2 卡再低 {" / ".join(str(nz(d)) for d in ds)} ms；单路、错开时没有作用。</li>')(
        [dd(pm(S2, "vws+W", cf), pm(S3, "vws+W", cf)) for cf in ("0_0", "0_0_0", "0_0_0_0", "0_0_0_0_0_0")])
    + '<li>realtime 与视频流规律相同（vLLM-Omni 用第 7 节改过的 realtime）。上一版报告里“3 路 M* 每个接口都快”是在到达差不受控时测的（3 个进程依次启动，M* 两次到达差 33–44 ms、vLLM-Omni 12 ms），已由本节替换。</li></ul></div>')
for mo, lab in (("vws+W", "视频流 + 预热"), ("rt+W", "realtime + 预热")):
    if any(pm(sy, mo, "0_0_0") for sy, _ in PSYS):
        add(fig(grouped([c[1] for c in PCFG], [(PLAB[sy], col, [pm(sy, mo, c[0]) for c in PCFG]) for sy, col in PSYS], width=1060, height=330,
                        ylabel=f"{lab}：稳态首 token 中位数（ms），很长指令"),
                f"{lab}。每格 3 个会话 × 每路 16–20 次回答（每会话第 4 次之后统计），全部答对。M* 最终·2 卡：编码合进 Thinker 节点；两节点·2 卡：编码器与 Thinker rank 0 同卡（对照）；3 卡：编码器独占第 3 卡。",
                f"{SRC['fusemulti']}（M* 最终·2 卡，12-22）、{SRC['phase']}、{SRC['phase_n']}（M* 两节点视频流）、{SRC['phase6']}（M* 两节点 realtime；vLLM-Omni 最终版）；bench/phase_multi_summary.py"))
_prow = []
for mo, mlab in (("vws+W", "视频流"), ("rt+W", "realtime")):
    for cf, cl in PCFG:
        if not any(PHM.get((sy, mo, cf)) for sy, _ in PSYS):
            continue
        cells = []
        for sy, _ in PSYS:
            r = PHM.get((sy, mo, cf))
            if not r:
                cells.append("待测")
                continue
            rk = r.get("rank")
            cells.append(f"<b>{round(r['median'])}</b>" + (f"<div class='small'>{' / '.join(map(str, rk))}</div>" if rk else "") + (f"<span class='tag t-no'>答错 {r['wrong']}</span>" if r["wrong"] else ""))
        _prow.append([mlab if cf == "0" else "", cl.replace("\n", " "), *cells])
add(table(["接口", "路数、到达", *[PLAB[sy] for sy, _ in PSYS]], _prow))
add('<p class="small">粗体：全部请求的中位数；小字：每一秒里按到达先后第 1 / 2 / … 个请求的中位数（同步时到达差 0–3 ms）。</p>')

add("<h3>11.1 为什么：同时到达的 3 个请求各自在哪里等</h3>")


def _ms_gantt(stats, sy, col):
    first = prank(sy, "vws+W", "0_0_0")
    if not stats or len(first) != 3:
        return []
    ing = stats["conductor ingest → first chunk"]["ranks"]
    rows = []
    for k in range(3):
        st0 = max(first[k] - ing[k], stats["recv → preprocess done"]["ranks"][k])   # 各指标按各自的完成先后排，个别请求会错位
        rows.append((f"第 {k + 1} 个请求", [(0, st0, "#9aa4b2", "前端"), (st0, first[k], col, "引擎：排队 + 编码 + Thinker")], f"{first[k]}"))
    return rows


if MDG.get("0_0_0:vws+W") and MST:
    _g = MDG["0_0_0:vws+W"]
    _vo_rows = []
    for k in range(3):
        _vo_rows.append((f"第 {k + 1} 个请求", [(0, _g["gen"][k], "#9aa4b2", "前端"), (_g["gen"][k], _g["sched"][k], "#d9a441", "等上一步算完"),
                                                 (_g["sched"][k], _g["first"][k], VO, "引擎：编码 + prefill")], f"{_g['first'][k]:.0f}"))
    _groups = [("vLLM-Omni 最终·2 卡（视频流 + 预热，3 路同步）", _vo_rows)]
    if MST7:
        _groups.append(("M* 最终·2 卡（合并节点，同上）", _ms_gantt(MST7, S2, COL2)))
    _groups.append(("M* 两节点·2 卡（同上）", _ms_gantt(MST, ST2, "#2f8f83")))
    add(fig(FI.gantt_svg(_groups, legend=[("#9aa4b2", "前端：收消息、渲染、处理图"), ("#d9a441", "已交给引擎，调度器还没看到"), (VO, "vLLM-Omni 引擎"), (COL2, "M* 图引擎（合并节点）"), ("#2f8f83", "M* 图引擎（两节点）")]),
            f"横轴：从 3 路同时提问起的毫秒数（中位数）。vLLM-Omni：会话层时间戳 + 调度器第一次查前缀的时刻（{_g['slots']} 组）；M*：客户端首 token 与请求时间线（进 conductor → 第一个输出块）。",
            f"{SRC['rt6multidiag']}/vo-final6（scripts/probes/g6_multi_diag.py）；{SRC['phase_stats']}/ms-fused-r4、ms-final-enc0-r4（bench/phase_stats_rank.py）"))
    _cov = _g.get("encoder_call_covers", {})
    _cov_s = MDG.get("0_333_667:vws+W", {}).get("encoder_call_covers", {})
    _cards = ['<div class="card"><h4>vLLM-Omni：第一个单独一步，其余等这一步算完再一起算</h4><ul>'
        f'<li>3 个请求交给引擎的时刻：{" / ".join(f"{x:.0f}" for x in _g["gen"])} ms（前端在同一个进程里，三个渲染略有先后）。</li>'
        f'<li>调度器第一次看到它们：{" / ".join(f"{x:.0f}" for x in _g["sched"])} ms。第 1 个一到就开算；第 2、3 个虽然只晚到 10–20 ms，却要等第 1 个那一步算完（约 {_g["sched"][1] - _g["sched"][0]:.0f} ms）调度器才看到。</li>'
        f'<li>原因是按步算：正在算的一步不能再加请求，第 2、3 个只能等下一步。和调度器同步还是异步无关：把 async_scheduling 打开（调度器类从 OmniARScheduler 换成 OmniARAsyncScheduler），结果不变（下方 A/B）。</li>'
        f'<li>第 2、3 个随后并成一批：同步时视觉编码每次覆盖 {"、".join(f"{k} 个请求 {v} 次" for k, v in sorted(_cov.items()))}；错开时 {"、".join(f"{k} 个请求 {v} 次" for k, v in sorted(_cov_s.items()))}。一批两个请求算 {_g["first"][1] - _g["sched"][1]:.0f} ms，比两次单独算（2 × {_g["first"][0] - _g["sched"][0]:.0f}）省一些，但两个都要等到这批算完才出第一个字。</li></ul></div>']
    if MST7:
        _i7 = MST7["conductor ingest → first chunk"]["ranks"]
        _t7 = MST7.get("Thinker:prefill_vision", {})
        _cards.append('<div class="card"><h4>M* 最终·2 卡（合并节点）：第 2、3 个一起出</h4><ul>'
            f'<li>进引擎 → 第一个输出块：{" / ".join(f"{x:.0f}" for x in _i7)} ms（单路 {MST7["conductor ingest → first chunk"]["single"]:.0f}）。</li>'
            f'<li>Thinker 的 prefill_vision（含节点内编码）每个请求：{" / ".join(f"{x:.0f}" for x in _t7.get("ranks", []))} ms（单路 {_t7.get("single")}）。</li>'
            '<li>推断（按各请求的时刻，没有逐步日志）：合并后像素直接进 Thinker 节点排队：第 1 个在算时第 2、3 个都已在队里，下一步一起算，所以两个几乎同时出。两节点时 Thinker 要等编码器一个一个交结果，请求是一个一个进来的。</li></ul></div>')
    _cards.append('<div class="card"><h4>M* 两节点·2 卡：一个接一个</h4><ul>'
        f'<li>3 个请求的前端（Rust 会话层 + data worker）各约 {MST["recv → preprocess done"]["ranks"][0]:.0f}–{MST["recv → preprocess done"]["ranks"][2]:.0f} ms，几乎同时进图引擎。</li>'
        f'<li>进引擎 → 第一个输出块：{" / ".join(f"{x:.0f}" for x in MST["conductor ingest → first chunk"]["ranks"])} ms（单路 {MST["conductor ingest → first chunk"]["single"]:.0f}），每个比前一个晚约 55–60 ms。</li>'
        f'<li>Thinker 每步只做一个请求的 prefill（每个约 {MST["Thinker:prefill_vision"]["ranks"][0]:.0f} ms），另一个请求的 decode 搭在同一步里（thinker_mixed）；视觉编码每个约 {MST["vision_encoder:prefill_vision"]["ranks"][0]:.0f} ms。</li>'
        '<li>所以第 1 个几乎不受影响，后面的依次出：中位数低，最后一个和 vLLM-Omni 差不多。</li></ul></div>')
    add('<div class="grid">' + "".join(_cards) + '</div>')
_n = [("0_0_0", 3), ("0_0_0_0", 4), ("0_0_0_0_0_0", 6)]
if all(_last(sy, cf) for sy, _ in PSYS for cf, _ in _n):
    add(fig(grouped([f"{k} 路同步" for _, k in _n], [(PLAB[sy], col, [_last(sy, cf) for cf, _ in _n]) for sy, col in PSYS], width=900, height=300,
                    ylabel="最慢那个请求的首 token（ms），视频流 + 预热"),
            "一组同时到的请求全部出完第一个字的时刻（按到达先后各路中位数里最大的）。每多一个请求，最慢的那个多等：" + "；".join(
                f"{PLAB[sy]} 约 {(_last(sy, '0_0_0_0_0_0') - _last(sy, '0_0_0')) / 3:.0f} ms" for sy, _ in PSYS) + "（3 → 6 路）。",
            f"{SRC['fusemulti']}、{SRC['phase']}、{SRC['phase_n']}、{SRC['phase6']}"))
_asy = [(lab, (ASY.get((mo, cf)) or {}).get("median"), (ASY.get((mo, cf)) or {}).get("rank")) for mo, lab0 in (("vws+W", "视频流"),) for cf, lab in (("0", "1 路"), ("0_0_0", "3 路同步"), ("0_333_667", "3 路错开"))]
add('<div class="grid"><div class="card"><h4>打开异步调度不改变结果（A/B，vLLM-Omni 2 卡）</h4>'
    + ('<ul>' + "".join(f'<li>{lab}：关 {pm(SV, "vws+W", cf)} → 开 <b>{round(v)}</b> ms' + (f'（{" / ".join(map(str, rk))}）' if rk else "") + '</li>'
                        for (lab, v, rk), cf in zip(_asy, ("0", "0_0_0", "0_333_667")) if v) + '</ul>'
       + '<p>视频流 + 预热，各 3 个会话，全部答对；差别都在波动范围内。realtime 同样（3 路同步 247 → 248 ms）。</p>'
       + '<p class="small">只把 Thinker 的 async_scheduling 打开（configs/qwen3omni_vllm_omni_thinker_async.yaml；本研究的只出文字配置照抄上游 qwen3_omni_moe_thinking.yaml，写着 false；上游完整三段配置的 Thinker 默认开）。服务日志确认换成了 OmniARAsyncScheduler（vllm_omni/config/stage_config.py 第 377 行选类）。数据 results/g6-rt6-async。</p>'
       if any(v for _, v, _ in _asy) else '<p>待测（results/g6-rt6-async）。</p>')
    + '</div><div class="card"><h4>第 3 张卡的作用</h4><ul>'
    + "".join(f'<li>{k} 路同步：3 卡 {nz(pm(S3, "vws+W", cf))}，最终·2 卡 {nz(pm(S2, "vws+W", cf))}，两节点·2 卡 {nz(pm(ST2, "vws+W", cf))} ms（中位数）。</li>' for cf, k in _n)
    + '<li>单路、错开时 3 卡不快（编码器挪卡只在多个请求重叠时有用），单路还多一次跨进程交接。</li>'
    '<li>推断（未做核函数级验证）：编码器独占一卡后，一个请求在编码时，另一个请求的 Thinker 可以同时在另外两张卡上算；2 卡时两者在同两张卡上抢。</li>'
    '<li>这是图形式的部署灵活性：编码器放哪张卡只是配置里的 ranks。vLLM-Omni 的视觉编码器在 Thinker 的模型里，本研究的部署里不能单独放卡（13.3）。</li></ul></div></div>')

# ---------------------------------------------------------------- 11.2 每步 token 上限（一个接一个）
def _phdir(path):
    out = {}
    d = P(path)
    if os.path.isdir(d) and glob.glob(os.path.join(d, "rec-p*")):
        for r in _phase_summarize(d, 4):
            out[(r["mode"], r["cfg"])] = r
    return out


def _packdir(path):
    """scripts/probes/g6_step_pack.py：回答那一簇里每个编码步覆盖几个请求。"""
    import subprocess
    d = P(path)
    if not glob.glob(os.path.join(d, "rec-p*")) or not os.path.exists(os.path.join(d, "server", "shim.log")):
        return {}
    out = os.path.join(d, "step_pack.json")
    subprocess.run([sys.executable, "scripts/probes/g6_step_pack.py", d, "--json", out], cwd=ROOT, capture_output=True)
    return load_json(out)


B_VO = {"默认（每步 ≤32768 token）": (_phdir(f"{SRC['phase6']}/vo-final6"), _packdir("results/g6-rt6-async/5880/vo-final6-async")),
        "每步 ≤384 token": (_phdir(f"results/g6-rt6-b384/{M}/vo-final6-b384"), _packdir(f"results/g6-rt6-b384/{M}/vo-final6-b384")),
        "每步 ≤512 token": (_phdir(f"results/g6-rt6-b512/{M}/vo-final6-b512"), _packdir(f"results/g6-rt6-b512/{M}/vo-final6-b512"))}
B_S8 = {"并发 ≤8，每步 ≤32768": _phdir(f"results/g6-rt6-s8/{M}/vo-final6-s8-b32768"), "并发 ≤8，每步 ≤384": _phdir(f"results/g6-rt6-s8/{M}/vo-final6-s8-b384")}
UB = summarize(sorted(glob.glob(P(f"results/g6-rt6-b384-single/{M}", "*", "records.jsonl"))))
_bm = lambda D, mo, cf: (lambda r: round(r["median"]) if r else None)(D.get((mo, cf)))
_br = lambda D, mo, cf: (D.get((mo, cf)) or {}).get("rank") or []
_B384 = B_VO["每步 ≤384 token"][0]
if _B384:
    add("<h3>11.2 让 vLLM-Omni 也一个接一个出：限制每步的 token 数（已测，无效）</h3>")
    _D0 = B_VO["默认（每步 ≤32768 token）"][0]
    _r3 = lambda D: _br(D, "vws+W", "0_0_0")
    _ms_ing = MST["conductor ingest → first chunk"]["ranks"] if MST else []
    add('<div class="callout"><ul>'
        f'<li><b>做法</b>：只改 vLLM-Omni 部署配置的 max_num_batched_tokens（每步最多算多少 token）32768 → 384 / 512。预热后一次回答新算约 312 token，一步只放得下一个回答的 prefill，想让同时到的请求像 M* 一样一个接一个出。</li>'
        f'<li><b>结果：没有变好</b>。3 路同步（2 卡，视频流 + 预热）按到达先后：默认 {" / ".join(map(str, _r3(_D0)))} ms，每步 ≤384 {" / ".join(map(str, _r3(_B384)))} ms，'
        f'M* 两节点·2 卡 {" / ".join(map(str, prank(ST2, "vws+W", "0_0_0")))} ms。第 2 个只早几毫秒，第 3 个反而晚约 {_r3(_B384)[-1] - _r3(_D0)[-1]} ms。'
        f'中位数 3 / 4 / 6 路：默认 {_bm(_D0, "vws+W", "0_0_0")} / {_bm(_D0, "vws+W", "0_0_0_0")} / {_bm(_D0, "vws+W", "0_0_0_0_0_0")}，每步 ≤384 {_bm(_B384, "vws+W", "0_0_0")} / {_bm(_B384, "vws+W", "0_0_0_0")} / {_bm(_B384, "vws+W", "0_0_0_0_0_0")} ms。</li>'
        '<li><b>原因 1：拆不干净</b>。第 2 个用掉约 312 token 后，这一步剩下的几十个 token 会分给第 3 个；只要第 3 个的图有一个 token 进了这一步，整张图就在这一步编码。所以第 2 步里仍然有两张图一起编码（下表“覆盖 2 个请求”），第 3 个剩下的部分再等一步。</li>'
        + (f'<li><b>原因 2：拆干净了也慢</b>。4 路同步时基本一个一个出，相邻两个差约 80–110 ms（{" / ".join(map(str, _br(_B384, "vws+W", "0_0_0_0")))} ms）；M* 两节点时相邻约 55–60 ms（进引擎 → 第一个输出块 {" / ".join(f"{x:.0f}" for x in _ms_ing)} ms）。'
           'vLLM-Omni 的一步把视觉编码和 Thinker prefill 放在同一个前向里先后做，每步还有一笔与 token 数无关的固定开销（MoE 读权重约 30 ms，第 9 节）；并成一批时这笔是分摊的，拆开后每个请求各付一次。</li>' if _ms_ing else "")
        + '<li>推断（未做核函数级验证）：M* 两节点时相邻约 55–60 ms，小于“编码 21 + Thinker prefill 52 ms”，说明下一个请求的视觉编码（编码器节点）和当前请求的 Thinker prefill 在时间上有重叠；vLLM-Omni 同一步里两者只能先后做。</li>'
        f'<li><b>最后一个请求两边几乎同时出</b>：3 / 4 / 6 路同步时最慢的那个，M* 两节点·2 卡 {nz(_last(ST2, "0_0_0"))} / {nz(_last(ST2, "0_0_0_0"))} / {nz(_last(ST2, "0_0_0_0_0_0"))} ms，'
        f'vLLM-Omni 2 卡 {nz(_last("vLLM-Omni 最终·2 卡", "0_0_0"))} / {nz(_last("vLLM-Omni 最终·2 卡", "0_0_0_0"))} / {nz((_br(B_S8["并发 ≤8，每步 ≤32768"], "vws+W", "0_0_0_0_0_0") or [None])[-1])} ms（6 路为并发上限 8）。总的计算量一样，差别在出的顺序：M* 一个接一个，所以中位数低；vLLM-Omni 先出一个、其余一起出。</li>'
        '<li><b>结论</b>：vLLM-Omni 保持默认（并批）；限制每步 token 数不建议，单路不预热时还要多付 40–60 ms（下表）。</li></ul></div>')
    _cfgs = [("0", "1 路"), ("0_333_667", "3 路错开"), ("0_0", "2 路同步"), ("0_0_0", "3 路同步"), ("0_0_0_0", "4 路同步"), ("0_0_0_0_0_0", "6 路同步")]
    _ser = [(LABT2, COLT2, [pm(ST2, "vws+W", c) for c, _ in _cfgs]),
            ("vLLM-Omni 最终·2 卡（每步 ≤32768，默认）", VO, [_bm(B_VO["默认（每步 ≤32768 token）"][0], "vws+W", c) for c, _ in _cfgs]),
            ("vLLM-Omni 最终·2 卡（每步 ≤384）", "#f59e0b", [_bm(_B384, "vws+W", c) for c, _ in _cfgs])]
    if B_VO["每步 ≤512 token"][0]:
        _ser.append(("vLLM-Omni 最终·2 卡（每步 ≤512）", "#fcd34d", [_bm(B_VO["每步 ≤512 token"][0], "vws+W", c) for c, _ in _cfgs]))
    add(fig(grouped([l for _, l in _cfgs], _ser, width=1060, height=330, ylabel="视频流 + 预热：稳态首 token 中位数（ms），很长指令"),
            "只改 vLLM-Omni 部署配置里的 max_num_batched_tokens（每步最多算多少 token），其余同最终版。预热后一次回答新算约 312 token，所以 384 / 512 时一步只放得下一个回答的 prefill。每格 3 个会话 × 每路 20 次回答，全部答对。",
            f"results/g6-rt6-b384、results/g6-rt6-b512（configs/qwen3omni_vllm_omni_thinker_b384.yaml、_b512.yaml）；默认与 M* 同第 11 节"))
    _rows = []
    for c, l in [("0_0_0", "3 路同步"), ("0_0_0_0", "4 路同步"), ("0_0_0_0_0_0", "6 路同步")]:
        for lab, D in [("M* 两节点·2 卡", None), ("vLLM-Omni 默认·2 卡", B_VO["默认（每步 ≤32768 token）"][0]), ("vLLM-Omni 每步 ≤384·2 卡", _B384), ("vLLM-Omni 每步 ≤512·2 卡", B_VO["每步 ≤512 token"][0])]:
            med = pm(ST2, "vws+W", c) if D is None else _bm(D, "vws+W", c)
            rk = prank(ST2, "vws+W", c) if D is None else _br(D, "vws+W", c)
            if med:
                _rows.append([l if lab.startswith("M*") else "", lab, f"<b>{med}</b>", " / ".join(map(str, rk))])
    add(table(["路数", "系统", "中位数", "按到达先后第 1 / 2 / … 个请求（ms）"], _rows))
    _pks = [(f"并发 ≤4，{lab}", pk) for lab, (_, pk) in B_VO.items()] + [(lab, _packdir(f"results/g6-rt6-s8/{M}/vo-final6-s8-b{b}")) for lab, b in (("并发 ≤8，每步 ≤32768", 32768), ("并发 ≤8，每步 ≤384", 384))]
    _pk = [[lab, *[(pk.get(f"{c}:vws+W") or {}).get("covers", {}) for c in ("0", "0_0_0", "0_0_0_0_0_0")]] for lab, pk in _pks if pk]
    if _pk:
        _fmt = lambda cv: "；".join(f"覆盖 {k} 个请求 {v} 次" for k, v in sorted(cv.items(), key=lambda x: int(x[0]))) or "—"
        add(table(["vLLM-Omni 2 卡，视频流 + 预热", "1 路", "3 路同步", "6 路同步"], [[a, _fmt(b), _fmt(c), _fmt(d)] for a, b, c, d in _pk]))
        add('<p class="small">回答那一簇里（每次提问后 400 ms 内）每个视觉编码步同时处理了几个请求的图（引擎测量 shim 的 mm_encoder 记录，scripts/probes/g6_step_pack.py）。“覆盖 2 个请求”= 两个回答并在同一步。默认一行为同配置下打开异步调度的那次测量（第 11 节 A/B，结果与关时相同）。</p>')
    if UB:
        _ub = lambda mo, i: (next((v for k, v in UB.items() if k[1] == mo and k[2] == i), None) or {}).get("steady")
        _mm = [("视频流 + 预热", "vws+W"), ("视频流 不预热", "vws"), ("realtime + 预热", "rt+W"), ("realtime 不预热", "rt"), ("聊天", "chat-sys")]
        add(table(["单路（vLLM-Omni 2 卡）", "短指令：默认", "短指令：每步 ≤384", "很长指令：默认", "很长指令：每步 ≤384"],
                  [[lab, u(VOF, m, "short"), _ub(m, "short"), u(VOF, m, "xlong"), _ub(m, "xlong")] for lab, m in _mm]))
        add(f'<p class="small">单路代价：不预热、聊天时一次要新算约 640 token（2 帧），每步 ≤384 时要分两步。数据 results/g6-rt6-b384-single/{M}。</p>')
    _S8a, _S8b = B_S8["并发 ≤8，每步 ≤32768"], B_S8["并发 ≤8，每步 ≤384"]
    if _S8a or _S8b:
        add(table(["vLLM-Omni 2 卡，视频流 + 预热", "1 路", "3 路同步", "4 路同步", "6 路同步"],
                  [["并发 ≤4（本研究配置），每步 ≤32768", *[_bm(B_VO["默认（每步 ≤32768 token）"][0], "vws+W", c) for c in ("0", "0_0_0", "0_0_0_0", "0_0_0_0_0_0")]],
                   ["并发 ≤4，每步 ≤384", *[_bm(_B384, "vws+W", c) for c in ("0", "0_0_0", "0_0_0_0", "0_0_0_0_0_0")]],
                   ["并发 ≤8，每步 ≤32768", *[_bm(_S8a, "vws+W", c) for c in ("0", "0_0_0", "0_0_0_0", "0_0_0_0_0_0")]],
                   ["并发 ≤8，每步 ≤384", *[_bm(_S8b, "vws+W", c) for c in ("0", "0_0_0", "0_0_0_0", "0_0_0_0_0_0")]]]))
        add('<p class="small">max_num_seqs（同时在引擎里的请求数上限）：上游只出文字配置为 1，本研究改为 4（预热与提问能同时在服务内）。6 路同时到达再加上预热会超过 4，后到的要排队；M* 没有这个上限。改成 8 后 6 路同步变成“先出 1 个、其余 5 个一起出”：中位数 304 → 374 ms，最慢的那个 411 → 377 ms，与 M* 两节点·2 卡的最慢一个（377 ms）相同；上限 4 时 5 个被分成两批，中位数低、最后一批更晚。两种都不改变“最慢的那个两边差不多”。数据 results/g6-rt6-s8（configs/qwen3omni_vllm_omni_thinker_s8_b32768.yaml、_s8_b384.yaml）。</p>')

# ================================================================== 五 图形式
add('<div id="p6"></div>' + part("六", "图形式", "M* 把模型写成图：分区、节点、walk；这在 G6 里有什么用、代价是什么"))
add(h2("s12", "12. G6 的收益来源与 M* 的 walk 结构"))
add(qa("<b>收益全部来自缓存复用；M* 中不存在可单独跳过的文本 walk</b>",
       "<b>是，只是 KV 复用。</b>能省的两边都省了：指令 0 计算（前缀缓存）、语音部分不跑（只出文字）、较早那帧不重算（编码缓存 + 预热）。"
       "M* 里<b>没有一个可以跳过的“文本 walk”</b>：指令和帧在同一个 prefill_vision 步里，命中的部分在 Thinker 节点内被切掉。第一轮（C1）把开头文本拆成单独一步，只省掉了被覆盖图像的编码和像素传输，那一步的 walk 照样跑：本轮实测多一个全部命中、不跑前向的 walk，首 token 多约 6 ms（walk 本身约 2 ms + 到下一个 walk 开始约 5 ms，12.2、13.4）。整个 walk 不跑要改 Thinker 的 KV 游标和位置推进，没有做（docs/v1/DESIGN.md 第 198 行）。剩下的是新帧，任何形式都省不掉。"))
add(fig(FI.walk_graph_svg(), "M* 把 Qwen3-Omni 写成 3 个分区、9 种 walk。一次 G6 回答只排 2 种：1 步 prefill_vision（视觉编码 → Thinker prefill）+ 几步 thinker_text_decode。"
        "图是上游的两节点结构（M* 两节点·3 卡也是这样）；M* 最终·2 卡把 prefill_vision 改成只有 Thinker 一个节点，编码在节点内（10.4）。",
        f"{loc(f'{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py', 'def get_graph_walk_graphs')}、{loc(f'{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py', 'def walk_plan(')}"))
add(fig(FI.prompt_compute_svg(3456, 312, 3768 - int(IW.get("new", 312))), "同一份提示（很长指令、预热后）在三种做法里怎么变成计算。斜线 = 命中、不算；色块 = 本步要算的 token。",
        f"{loc(f'{MS_SRC}/mstar/engine/engine.py', 'def _skip_cached_prefix(')}（整段命中则返回 None，跳过前向）；拆步结果见 docs/v1/DESIGN.md"))
add(excerpt(f"{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py", "def _thinker_steps(", 24, title="提示怎么切成步"))
add(excerpt(f"{MS_SRC}/mstar/engine/engine.py", "def _skip_cached_prefix(", 30, hl=("return None",), title="命中部分在节点内切掉"))
_lab_s = (u(M2, "vws+W", "short"), u(M2, "vws+W"), u(VOF, "vws+W", "short"), u(VOF, "vws+W"))
add(table(["这一部分", "vLLM-Omni", "M*", "本场景结果"], [
    ["语音部分（Talker / Code2Wav）", "只部署 Thinker", "walk_plan 不排（只出文字）", "两边都不跑"],
    ["指令的 prefill 计算", "前缀缓存：调度只排未命中 token", "前缀缓存：Thinker 节点切掉命中部分", "两边都 0"],
    ["指令单独成一个 walk 再跳过", "无此概念", "本来就没有；第一轮拆出来后只省了编码和传输，walk 仍跑", "空 walk 首 token 仍多约 6 ms，拆步反而多付（12.2）"],
    ["新 token 读指令的 KV（注意力）", "必须", "必须", f"不可跳：答案依赖指令。代价很小：短 / 很长指令 M* {_lab_s[0]} / {_lab_s[1]}，vLLM-Omni {_lab_s[2]} / {_lab_s[3]} ms"],
    ["已预热帧的视觉编码", "编码器缓存命中", "编码缓存命中", "两边都省"],
    ["已预热帧的 KV", "原生对不上；最终版命中", "命中", "两边最终版都省"],
    ["新到的帧（编码 + prefill）", "必须", "必须", "下限"],
]))

add("<h3>12.1 prefill_vision 这个 walk：文本和图像各走哪条路</h3>")
add('<p class="small">下图按两节点结构画（上游、M* 两节点·3 卡）。M* 最终·2 卡里“编码器节点”这一列合进 Thinker 节点：像素直接交给 Thinker，Thinker 在准备输入时先编码新帧，再拼行、前向；文本的走法不变。</p>')
_newt = int(IW.get("new", 312)) if IW else 312
add(fig(F.pv_walk_seq_svg(_newt, 3768 - _newt),
        "一次 G6 回答（很长指令、预热后）。文本不进编码器：Thinker 节点把文本 id 过 embed_tokens（和 prefill_text 是同一段代码、同一组层），与编码器给的图像嵌入按位置拼成一整行，一次前向算完。",
        f"{loc(f'{MS_SRC}/mstar/model/qwen3_omni/submodules.py', 'def _grouped_image_row(')}（拼行）、{loc(f'{MS_SRC}/mstar/model/qwen3_omni/submodules.py', 'def _text_around(')}（文本段）、{loc(f'{MS_SRC}/mstar/engine/engine.py', 'def _skip_cached_prefix(')}（切掉命中）"))
add(table(["请求里有什么", "切成几步（_thinker_steps）", "走哪个 walk", "经过的节点"], [
    ["只有文本（例如只发指令、纯文字聊天）", "相邻文本合成一段 → 1 步", "prefill_text", "Thinker"],
    ["文本 + 1 张图 + 文本", "1 步：图连同它前后的文本", "prefill_vision", "编码器 → Thinker"],
    ["G6：指令 + 2 帧（每轮没有问题文字）", "两帧相邻、中间没有文本 → 合成 1 步（MSTAR_GROUP_IMAGES）", "prefill_vision", "编码器 → Thinker"],
    ["同上，不合成（上游默认）", "2 步：[指令, 帧 1]、[帧 2, 模板收尾]", "prefill_vision × 2", "每步都是编码器 → Thinker"],
    ["文本 + 图 + 文本 + 图 + 文本", "每张图连同它前面的文本一步，最后一步带上收尾文本", "prefill_vision × 2", "同上"],
    ["只有图、没有用户文字", "模板本身有开头（system / user 标记）和收尾，仍是文本 + 图 + 文本", "prefill_vision", "编码器 → Thinker"],
    ["G6 + 指令单独一步（F4，只为测量）", "[指令]、[帧 1, 帧 2, 模板收尾]", "prefill_text + prefill_vision", "Thinker；编码器 → Thinker"],
]))
add(f'<p class="small">“模板收尾”是对话模板固定加在图像后面的 &lt;|im_end|&gt; 和 assistant 开头（共 5 个 token），不是用户问题。G6 每一轮都没有问题文字（video.query 的 text 为空，聊天接口的 user 消息只有图片），回答什么由指令决定。</p>')
add(f'<p class="small">本研究的视频会话（/v1/video/stream）不会单独发指令：指令只存在会话里，第一个引擎请求就是 [指令 + 第一帧]（预热或第一次回答）。'
    f'客户端如果只发文字（聊天接口），就是 prefill_text。代码：{loc(f"{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py", "def _thinker_steps(")}；'
    f'{loc(f"{MS_SRC}/rust/server/src/video_session.rs", "/// One engine request over [instructions] + `frames`")}。</p>')

add("<h3>12.2 把指令拆成单独的文本 walk、命中后整段跳过（已测）</h3>")
add('<p class="small">这组测量在两节点·2 卡上做（12-22 同日，与合并节点同一批）。拆不拆和编码在哪个节点无关：合并节点时指令同样在 Thinker 里被切掉，拆开同样多一个 walk。</p>')
_sp = lambda m, i="xlong": u("M* 指令单独 walk·2 卡", m, i, D=FU)
_b0 = lambda m, i="xlong": u("M* 2 卡（编码器同卡）", m, i, D=FU)
_wg = load_json(f"{SRC['nsys_r6']}/ms-split/walkgap-warm.json") or {}
_hs, _hx = load_json(f"results/g6-nsys-handoff-short/{M}/ms-a1a2/handoff-warm.json"), None
add(table(["做法", "prefill_vision 里有什么", "指令那部分", "状态", "视频流 + 预热（ms）", "不预热（ms）"], [
    ["现在（两节点·2 卡，同日对照）：指令和图在同一个 walk", "[指令, 帧 1, 帧 2, 模板收尾]", "前缀命中，在 Thinker 节点里切掉，0 计算，不多 walk", "<span class='tag t-ok'>最终版</span>", nz(_b0("vws+W")), nz(_b0("vws"))],
    ["拆开：指令单独一个 prefill_text walk，图像 walk 只放帧和模板收尾", "[帧 1, 帧 2, 模板收尾]", "单独一个 walk；全部命中时不跑前向，但 walk 照样派发、完成、再推进", "<span class='tag t-mid'>已实现（F4）、已测</span>", nz(_sp("vws+W")), nz(_sp("vws"))],
    ["拆开 + 命中后整段不发", "同上", "conductor 不发这个 walk", "<span class='tag t-no'>未实现</span>", "最好等于“现在”", "最好等于“现在”"],
]))
add('<div class="grid"><div class="card"><h4>拆开没有优势：为什么</h4><ul>'
    '<li><b>指令本来就 0 计算。</b>现在指令在图像 walk 的行首，命中的部分在 Thinker 节点里、前向之前就切掉了（_skip_cached_prefix），不需要单独的 walk 来“跳过”它。</li>'
    f'<li><b>多一个 walk 就多一份固定开销。</b>指令 walk 全部命中、不跑前向，首 token 仍多 {nz(dd(_sp("vws+W"), _b0("vws+W")))} ms：空 walk 本身 {_wg.get("body", "—")} ms，加上它结束到下一个 walk 开始 {_wg.get("tot", "—")} ms（13.4）。walk 之间是串行的，编码器不依赖指令 walk，也要等它走完这一圈才拿到像素。</li>'
    f'<li><b>不预热时更糟（+{nz(dd(_sp("vws"), _b0("vws")))} ms）。</b>前缀缓存按 128 token 的页命中：每次回答命中 3072 token（24 页），指令最后不满一页的几十个 token 要重算。现在这几十个 token 和新帧在同一次前向里，几乎不花时间；拆开后要单独跑一次 Thinker 前向，MoE 一次前向最少约 30 ms。</li>'
    '<li><b>“整段不发”最好也只能回到现在的水平。</b>要不发这个 walk，图像 walk 就得从指令之后的 KV 位置接着写、并接上指令的缓存，这正是现在“指令留在行首、命中后切掉”做的事；所以没有单独实现。</li></ul></div>'
    '<div class="card"><h4>把已命中的指令留在 walk 里，代价是 0（实测）</h4><ul>'
    f'<li>同为 2 卡、视频流 + 预热：短指令（约 20 token）{nz(_b0("vws+W", "short"))} ms，很长指令（约 3100 token，全部命中）{nz(_b0("vws+W"))} ms，不随指令长度变长。</li>'
    + (f'<li>Thinker 主机上的准备工作也一样（3 卡、第四轮、nsys）：prepare_inputs 短 / 很长指令 {_hs["summary"].get("prepare_ms")} / {(load_json(SRC["nsys_r4"] + "/ms-a1a2/handoff-warm.json") or {}).get("summary", {}).get("prepare_ms")} ms，plan {_hs["summary"].get("plan_ms")} / {(load_json(SRC["nsys_r4"] + "/ms-a1a2/handoff-warm.json") or {}).get("summary", {}).get("plan_ms")} ms。</li>' if _hs else "")
    + '<li>什么情况下拆开才可能有用：引擎允许下一个 walk 的编码器不等上一个 walk 就开始（walk 之间并行）。M* 现在不支持；这也是 13.4 里“提前发下一个 walk 的输入”那一条。</li></ul></div></div>')

add(h2("s13", "13. 图形式的价值，以及每次回答的固定开销"))
add('<div class="callout"><ul><li>能“跳”的已经都跳了；剩下一条关键路径：<b>新帧 → 预处理 → 视觉编码 → Thinker prefill → 首 token</b>，这条路上没有可跳的 walk。</li>'
    f'<li>M* 多出来的固定开销不是“图”这个抽象本身，而是能改的几件事：CUDA 图档位补齐（改配置，已改）、两个节点之间的交接（逐段见 13.4；最终·2 卡已合成一个节点，同为 2 卡单路 {_rg(_dm(M2, MT2))} ms，13.5）。</li>'
    '<li>图形式真正的价值在<b>放置、档位都是配置</b>：编码器挪到第 3 卡，单路几乎无效，3 路时明显赢（第 11 节）。vLLM-Omni 要做到同样的放置需要另配编码器实例和传输（13.3）。</li></ul></div>')
add("<h3>13.1 一次回答的关键路径与各段优化空间</h3>")
_q2, _q3 = P6[M2][0], P6[MSF][0]
if _q2 and _q3 and F_VO_W:
    _f1 = lambda p, k: f"{p[k]:.1f}" if k == "gap" else f"{p[k]:.0f}"
    add(table(["段（很长指令，预热后，新算 1 帧；nsys 中位数 ms）", "M* 最终·2 卡（合并节点）", "M* 两节点·3 卡", "vLLM-Omni 最终·2 卡", "可否省去", "优化方式"], [
        ["提问 → GPU 开始：收消息、解码、预处理、渲染 / 分词、调度", _f1(_q2, "front"), _f1(_q3, "front"), _f1(F_VO_W, "front"), "不能：新帧必须现处理", "较早那帧已在预热时做完；M* 指令分词走缓存"],
        ["视觉编码（新帧）", _f1(_q2, "enc"), _f1(_q3, "enc"), _f1(F_VO_W, "enc"), "不能", "档位贴步长（13.2，已做）；合并节点的编码还没捕获 CUDA 图（13.5）"],
        ["编码完 → Thinker 开始（交接）", _f1(_q2, "gap"), _f1(_q3, "gap"), _f1(F_VO_W, "gap"), "能", "2 卡已合成一个节点；3 卡是两个节点，逐段见 13.4"],
        ["Thinker prefill（约 300 token）→ 首 token", _f1(_q2, "thk"), _f1(_q3, "thk"), _f1(F_VO_W, "thk"), "不能", "MoE 已在带宽下限附近（第 9 节）"],
        ["指令、语音部分、较早那帧", "0", "0", "0", "已经跳过", "前缀缓存 / 只出文字 / 预热"],
        ["首 token（nsys 采集下）", f"<b>{_q2['ttft']:.0f}</b>", f"<b>{_q3['ttft']:.0f}</b>", f"<b>{F_VO_W['ttft']:.0f}</b>", "", ""],
    ]))
    add(f'<p class="small">M*：{SRC["nsys_r6"]}（12-22，每列 {_q2["n"]} 次回答）；vLLM-Omni：{SRC["nsys_final"]}/vllm-omni（12-17，9 次）。段的切法同 10.1。</p>')
add("<h3>13.2 固定开销 ①：CUDA 图档位补齐（以及每步预算）</h3>")
if all(SC.values()):
    _cats = [("text", 60), ("text", 150), ("text", 300), ("text", 600), ("image", 1), ("image", 2)]
    _cl = []
    for k in _cats:
        t = SC["mstar-final"].get(k, (None, None))[1]
        _cl.append((f"文本\n约 {t} token" if k[0] == "text" else f"图 {k[1]} 张\n约 {t} token"))
    add(fig(FI.step_cost_svg(_cl, [("M* 原生·2 卡", MS_PALE, [SC["mstar-native"].get(k, (None,))[0] for k in _cats]),
                                   ("M* 第三轮最终·3 卡", MS, [SC["mstar-final"].get(k, (None,))[0] for k in _cats]),
                                   ("vLLM-Omni 原生·2 卡", VO_PALE, [SC["vllm-omni-default"].get(k, (None,))[0] for k in _cats]),
                                   ("vLLM-Omni 最终·2 卡", VO, [SC["vllm-omni-tuned"].get(k, (None,))[0] for k in _cats])]),
            "一次不带缓存的 prefill（max_tokens 1）的首 token，每格 20 次中位数。M* 原生 2 卡计算（第 3 卡只放 Talker），M* 第三轮最终版 3 卡（两节点，编码器独占一卡），vLLM-Omni 两种都是 2 卡。",
            f"results/g6-final-stepcost/{M}/*.jsonl（scripts/run_g6_step_cost_buckets_cuda.sh、run_g6_step_cost_vllm_tuned_cuda.sh）"))
    add('<div class="grid"><div class="card"><h4>读法</h4><ul>'
        f'<li><b>档位补齐</b>：M* 把 Thinker prefill 和视觉编码都捕获成 CUDA 图，按档位回放；原生档位是 2 的幂，1 张图约 1200 patch 补到 2048、约 300 token 补到 512。最终版在步长附近加档：1 张图 {SC["mstar-native"][("image", 1)][0]} → {SC["mstar-final"][("image", 1)][0]} ms。</li>'
        f'<li><b>每张图一对 walk</b>：原生 2 张图比 1 张多 {SC["mstar-native"][("image", 2)][0] - SC["mstar-native"][("image", 1)][0]} ms；最终版把相邻的图并成一组，只多 {SC["mstar-final"][("image", 2)][0] - SC["mstar-final"][("image", 1)][0]} ms（vLLM-Omni 多 {SC["vllm-omni-tuned"][("image", 2)][0] - SC["vllm-omni-tuned"][("image", 1)][0]} ms）。在 M* 里 walk 越少越快。</li>'
        f'<li><b>每步预算</b>：M* 每步最多 1024 token，约 2600 token 的提示分 3 步：{SC["mstar-final"][("text", 600)][0]} ms；vLLM-Omni 一步算完：{SC["vllm-omni-tuned"][("text", 600)][0]} ms。G6 预热后每次只新算约 300–430 token，碰不到这个上限；换指令（不预热）时碰得到（第 14 节）。</li>'
        '</ul></div><div class="card"><h4>这是图形式的长处</h4><ul>'
        '<li>档位在 M* 里是配置（prefill_token_buckets），可以按节点、按 walk 分别给；vLLM-Omni 的 prefill 不捕获，没有这个旋钮，也没有这笔补齐的账。</li>'
        '<li>vLLM-Omni 不是 eager 模式：enforce_eager false，CUDA 图模式 FULL_AND_PIECEWISE，捕获大小 [1, 2, 4, 8]（服务日志）。这些档只覆盖解码和很小的步；G6 一次几百 token 的 prefill 超出捕获范围，走 torch.compile 编译过的前向、不回放图；视觉编码器不捕获。</li>'
        '<li>档位不能无限加：每档占显存。编码器和 Thinker 同卡时 rank 0 捕获不全（第二轮加太多档全部掉回不捕获；现在的档位只有 Thinker 的 22 / 102 档和视觉编码的 2 / 8 档回落，单路用到的档都在）；编码器挪到第 3 卡后全部装下。</li>'
        f'<li>M* 原生没有 5880 的 MoE 表，所以“原生”一列同时包含档位和 MoE 表两项；vLLM-Omni 加不加表单步只差 0–3 ms。</li></ul></div></div>')
    _sct = [[(f"文本 {SC['mstar-final'][k][1]} token" if k[0] == "text" else f"图 {k[1]} 张"), SC["mstar-native"].get(k, ("—",))[0], SC["mstar-final"].get(k, ("—",))[0],
             SC["vllm-omni-default"].get(k, ("—",))[0], SC["vllm-omni-tuned"].get(k, ("—",))[0]] for k in _cats]
    add('<details><summary>数字（点开）</summary>' + table(["一次 prefill（ms）", "M* 原生·2 卡", "M* 第三轮最终·3 卡", "vLLM-Omni 原生·2 卡", "vLLM-Omni 最终·2 卡"], _sct) + '</details>')
add("<h3>13.3 固定开销 ②：编码器放在哪里</h3>")
_u3 = lambda m, i="xlong": f"{nz(u(MT2, m, i))} / {nz(u(M2, m, i))} / {nz(u(MSF, m, i))}"
_p3 = lambda cf: f"{nz(pm(ST2, 'vws+W', cf))} / {nz(pm(S2, 'vws+W', cf))} / {nz(pm(S3, 'vws+W', cf))}"
add(table(["视频流 + 预热（ms）", "两节点·2 卡（编码器与 Thinker rank 0 同卡）/ 合并节点·2 卡（最终）/ 两节点·3 卡（编码器独占）"], [
    ["单路 · 很长指令", _u3("vws+W")], ["单路 · 短指令", _u3("vws+W", "short")], ["单路 · 很长指令 · 不预热", _u3("vws")],
    ["3 路同时（中位数）", _p3("0_0_0")], ["4 路同时", _p3("0_0_0_0")], ["6 路同时", _p3("0_0_0_0_0_0")], ["3 路错开", _p3("0_333_667")]]))
add('<div class="grid"><div class="card"><h4>单路：合进 Thinker 最快，独占一卡没有收益</h4><p>单路是一条串行的链：新帧 → 编码 → prefill → 首 token。编码放到别的卡，这条链不会变短，还要多一次跨进程交接（13.4 的 ③④）。'
    '编码合进 Thinker 节点后，交接的登记、调度、plan 和编码内核同时进行，链最短。</p></div>'
    '<div class="card"><h4>多路同时到达：独占一卡赢</h4><p>编码器在第 3 张卡上时，一个请求在编码，另一个请求的 Thinker 可以同时在另外两张卡上算（推断，未做核函数级验证）；2 卡时（两节点或合并节点）两者都在同两张卡上。错开到达时三者没有差别（第 11 节）。'
    '两节点·2 卡时 rank 0 还少捕获几档 CUDA 图（Thinker 102 档中 22 档，视觉编码 8 档中 2 档；单路用到的档都在），影响没有单独验证。</p>'
    '<p class="small">vLLM-Omni 本轮部署里，视觉编码器在 Thinker 的模型里，和 Thinker 同卡、同一个前向。vLLM 0.34 另有把编码器拆成单独实例、经连接器传编码输出的实验功能（ec_transfer_config），vLLM-Omni 也能按阶段分卡（Thinker / Talker / Code2Wav）；Qwen3-Omni 的编码器单独放卡在 vLLM-Omni 里没有现成部署，本研究未测。M* 的区别是编码器本来就是一个节点，换卡只改配置里的 ranks，合进 Thinker 只要一个开关。</p></div></div>')
add("<h3>13.4 固定开销 ③：节点之间与 walk 之间（逐段实测）</h3>")


_HP = [("①", "编码 GPU 算完 → 编码器 worker 发现", "enc_gpu_e", "enc_sync_e"),
       ("②", "编码器 worker 后处理：登记输出（拷到主机共享内存）、路由、发消息", "enc_sync_e", "enc_rt_e"),
       ("③④", "消息到 Thinker worker、读入（主机 → GPU）、检查就绪", "enc_rt_e", "thk_sched_s"),
       ("⑤", "Thinker 调度、组批（两张 TP 卡同步决定）→ GPU 线程接手", "thk_sched_s", "thk_walk_s"),
       ("⑥", "检查输入 + prepare_inputs（编码输出拼进整行：指令、两帧、模板收尾）", "thk_walk_s", "prepare_e"),
       ("⑦", "declare / admit（KV 页、前缀命中）/ plan（注意力、采样）/ preprocess（拷进 CUDA 图缓冲）", "prepare_e", "forward_s"),
       ("⑧", "发射 CUDA 图 → GPU 开始", "forward_s", "thk_gpu_s")]
_HPAL = ["#cbd5e1", "#b7862b", "#d9a441", "#e7bf6e", "#7fb8b1", "#2f8f83", "#94a3b8"]
_h2, _h3 = _hn("ms-enc0"), _hn("ms-3c")
_tot2, _tot3 = hmed("ms-enc0", "enc_gpu_e", "thk_gpu_s"), hmed("ms-3c", "enc_gpu_e", "thk_gpu_s")
_ww = hmed("ms-enc0", "thk_gpu_e", "dec_gpu_s")
_sp_w, _sp_n = diff(u("M* 指令单独 walk·2 卡", "vws+W", D=FU), u("M* 2 卡（编码器同卡）", "vws+W", D=FU)), diff(u("M* 指令单独 walk·2 卡", "vws", D=FU), u("M* 2 卡（编码器同卡）", "vws", D=FU))
_ng_w = diff(u("M* 每帧一对 walk·2 卡", "vws+W", D=FU), u("M* 2 卡（编码器同卡）", "vws+W", D=FU))
if _h2 and _h3:
    add('<div class="callout"><ul>'
        f'<li>两节点部署（M* 两节点·3 卡、两节点·2 卡）的“交接”在<b>同一个 walk 里两个节点之间</b>：G6 预热后每次回答只有一个 prefill walk（prefill_vision），里面是“视觉编码器 → Thinker”两个节点。编码 GPU 算完到 Thinker 前向在 GPU 上开始，GPU 空等 <b>{_tot2} ms（2 卡）/ {_tot3} ms（3 卡）</b>。</li>'
        f'<li>walk 之间的固定开销小得多：同一节点上 prefill walk → decode walk，GPU 空等 {_ww} ms（decode 那步提前 plan 好了）；多出一个<b>不跑前向</b>的空 walk，首 token 多 {_sp_w} ms。</li>'
        f'<li>多出的 walk 如果要算哪怕几十个 token，就要单独跑一次 Thinker 前向，MoE 一次前向最少约 30 ms：指令单独成 walk、不预热时 +{_sp_n} ms；每帧一对 walk +{_ng_w} ms（13.5）。</li>'
        '<li>交接里最大的三块是编码器那边的后处理（登记、拷贝、发送）、Thinker 拼行（prepare_inputs）和 plan 这一串。数据拷贝本身（每卡约 10 MB，DMA 约 0.4 ms）不大，花时间的是主机上的簿记。</li></ul></div>')
    add(fig(S.stacked([("3 卡（编码器独占第 3 卡）", {f"s{i}": hmed("ms-3c", b, e) for i, (_, _, b, e) in enumerate(_HP)}, f"{_tot3} ms"),
                       ("2 卡（编码器与 Thinker rank 0 同卡）", {f"s{i}": hmed("ms-enc0", b, e) for i, (_, _, b, e) in enumerate(_HP)}, f"{_tot2} ms"),
                       ("合并成一个节点·2 卡", {"s6": hmed("ms-fused", "prep_gpu_e", "thk_gpu_s")}, f"{hmed('ms-fused', 'prep_gpu_e', 'thk_gpu_s')} ms")],
                      [(f"s{i}", f"{n} {short}", _HPAL[i], INK) for i, ((n, _, _, _), short) in enumerate(zip(_HP, ["发现", "编码器后处理", "消息、读入", "调度", "拼行", "plan 等", "发射"]))], width=1100, label_w=250,
                      title="节点之间的交接拆分"),
            "编码 GPU 算完 → Thinker prefill 在 GPU 上开始，各段是每次回答的中位数（很长指令、视频流 + 预热，每种 28 次回答）。合并节点没有 ①–⑥ 这些步骤，剩下的是编码内核结束后 Thinker 的 plan 等（画在 ⑧ 的位置）。各段中位数相加与合计的中位数可差 1 ms。nsys 采集会让主机上的每段变长一点。",
            f"{SRC['nsys_r6']}/ms-enc0、ms-3c、ms-fused/handoff-warm.json（scripts/probes/g6_handoff_nsys.py，nsys NVTX + CUPTI 内核时间）"))
    add(table(["段", "做什么", "2 卡（ms）", "3 卡（ms）", "能否省 / 怎么省"], [
        [n, lab, hmed("ms-enc0", b, e), hmed("ms-3c", b, e), how] for (n, lab, b, e), how in zip(_HP, [
            "—",
            "合并节点后没有；不合并时：只传新帧（较早那帧 Thinker 已有缓存，现在两帧都传，数据减半）、编码输出 GPU 直传",
            "合并节点后没有；3 卡时是跨进程读入，2 卡时 rank 0 在本进程（几乎为 0）",
            "合并节点后变成一次调度（不再等编码结果再调度）",
            "合并节点后与编码并行（编码内核在 GPU 上跑时 CPU 继续拼行）",
            "同上；不合并时可以在编码期间提前 plan（未做）",
            "—"])]))
    add(f'<p class="small">代码：② {loc(f"{MS_SRC}/mstar/worker/step_executor.py", "worker.postprocess.runtime")}（STORE → SEND）；⑥ {loc(f"{MS_SRC}/mstar/model/qwen3_omni/submodules.py", "def _grouped_image_row(")}；'
        f'⑦ {loc(f"{MS_SRC}/mstar/engine/engine.py", "engine.plan.fresh")}。拷贝：编码卡 4 个张量各 2.46 MB（两帧的嵌入和 3 层 deepstack）拷到锁页内存，每张 Thinker 卡再拷上来（nsys 的 MEMCPY 记录）。</p>')
    _nv = {"2": hmed("ms-enc0", "enc_sync_e", "enc_rt_e"), "34": hmed("ms-enc0", "enc_rt_e", "thk_sched_s"), "5": hmed("ms-enc0", "thk_sched_s", "thk_walk_s"),
           "6": hmed("ms-enc0", "thk_walk_s", "prepare_e"), "7": hmed("ms-enc0", "prepare_e", "forward_s"), "tot": _tot2}
    add(fig(F.node_handoff_seq_svg(_nv), "2 卡（编码器与 Thinker rank 0 同卡），很长指令、视频流 + 预热，28 次回答中位数（nsys）。", f"{SRC['nsys_r6']}/ms-enc0/handoff-warm.json"))
    add('<div class="grid"><div class="card"><h4>同一个 walk 里，为什么两个节点之间也慢</h4><ul>'
        '<li><b>walk 只是“先编码、再 prefill”的计划，不是一次执行。</b>每个节点由它所在的 worker 单独当作一步来跑：编码器那一步要先结束、把输出交出去，Thinker 那一步才开始排。</li>'
        '<li><b>Thinker 这一步完全由数据触发。</b>编码输出到达之前，Thinker 不知道这个请求能不能进这一步，所以调度、组批、拼行、KV 准入、注意力 plan、拷进 CUDA 图缓冲全部排在编码之后，一项接一项（⑤⑥⑦，共约 10 ms）。</li>'
        '<li><b>输出要经过传输层。</b>编码器的输出先登记、拷到锁页内存、按图路由给 Thinker 的两张卡、发消息（②），即使 rank 0 就在同一张卡上也一样走这一套；3 卡时 Thinker 还要跨进程读回 GPU（③④）。</li>'
        '<li>vLLM-Omni 没有这段：编码和 prefill 在同一个进程的同一步里，编码输出留在显存里直接用，一次调度、一次 plan。</li></ul></div>'
        '<div class="card"><h4>能不能避免</h4><ul>'
        f'<li><b>合成一个节点（已做、已测，13.5）：</b>编码在 Thinker 自己的 prepare_inputs 里跑，没有 ②③④，⑤只排一次，⑥⑦和编码内核在 GPU 上同时进行；交接 {_tot2} → {hmed("ms-fused", "prep_gpu_e", "thk_gpu_s")} ms，单路快 6–12 ms。</li>'
        '<li>不合并时（未做）：编码期间就让 Thinker 先调度、先 plan（与图无关的部分）；只传新帧（现在两帧都传，较早那帧 Thinker 已有缓存）；编码输出 GPU 直传，不经锁页内存。估计能省 ⑤⑦ 和 ② 的一部分。</li></ul></div></div>')
    _wgv = load_json(f"{SRC['nsys_r6']}/ms-split/walkgap-warm.json") or {}
    if _wgv:
        add(fig(F.walk_walk_seq_svg(_wgv), f"指令单独 walk（F4）、预热后，指令 walk 全部命中、不跑前向；{_wgv.get('n')} 次回答中位数（nsys，2 卡）。",
                f"{SRC['nsys_r6']}/ms-split/walkgap-warm.json（scripts/probes/g6_walk_gap_nsys.py）"))
        add('<div class="grid"><div class="card"><h4>walk 之间慢在哪里：哪怕整段命中、什么都不算</h4><ul>'
            f'<li>空 walk 本身 {_wgv.get("body")} ms：Thinker 照样收输入、prepare、admit（这时才知道全部命中），只是不跑前向。</li>'
            f'<li>walk 结束 → 下一个 walk 开始 {_wgv.get("tot")} ms：worker 报告完成（{_wgv.get("a")}）→ conductor 推进到下一个 walk、发它的输入（{_wgv.get("b")}）→ 消息（{_wgv.get("c")}）→ 下一个节点读入、调度、准入（{_wgv.get("d")}）。</li>'
            '<li>关键是<b>下一个 walk 的输入要等上一个 walk 完成才发</b>：编码器根本不依赖指令 walk，也要等这一圈才拿到像素。</li>'
            f'<li>同一节点上的 prefill → decode 只要 {_ww} ms GPU 空等，因为 decode 那一步在 prefill 期间就提前 plan 好了（worker.plan_thread.pre_plan）。</li></ul></div>'
            '<div class="card"><h4>能不能避免</h4><ul>'
            '<li><b>不产生 walk 边界（已做）：</b>指令留在图像 walk 里、相邻的帧并成一组，一次回答只有一个 prefill walk。这是现在用的办法，也是最有效的。</li>'
            '<li>提前发下一个 walk 的输入（未做，要改引擎）：walk 计划在请求进来时就定了，conductor 可以在上一个 walk 还在跑时就把像素发给编码器，让不依赖上一个 walk 的节点先开始。</li>'
            '<li>空 walk 在 worker 上走快路径（未做）：全部命中且不需要采样时不进 GPU 线程、直接报告完成，只能省掉 walk 本身那约 2 ms，conductor 那一圈省不掉。</li>'
            '<li>服务端知道指令已缓存时不排这个 walk：等价于把指令放回图像 walk（12.2），也就是现在的做法。</li></ul></div></div>')
    _wk_rows = [
        ["节点之间（同一个 walk 内）", "编码器 → Thinker：上表 ①–⑧", f"GPU 空等 {_tot2} ms（2 卡）/ {_tot3} ms（3 卡）", "nsys，每次回答都有"],
        ["walk 之间（同一节点，下一步已提前 plan）", "Thinker prefill walk → decode walk", f"GPU 空等 {_ww} ms", "nsys；不在首 token 路径上"],
        ["多一个空 walk（全部命中、不跑前向）", "指令单独成 walk，预热后", f"首 token +{_sp_w} ms",
         f"单路 54 次回答中位数。nsys：编码器 walk 晚开始 {round(hmed('ms-split', 'ingest_e', 'enc_s') - hmed('ms-enc0', 'ingest_e', 'enc_s'), 1) if _hn('ms-split') else '—'} ms"
         f" = 空 walk 本身 {hmed('ms-split', 'prev_walk_s', 'prev_walk_e')} + 它结束到下一个 walk 开始 {hmed('ms-split', 'prev_walk_e', 'enc_s')} + 多一次派发"],
        ["多一个要算的 walk", "指令单独成 walk、不预热：前缀按 256 token 的页命中，指令末尾不满一页的几十个 token 单独跑一次前向", f"首 token +{_sp_n} ms", "同上"],
        ["多一对 walk（编码器 + Thinker）", "两帧不并组、每帧一对 walk", f"首 token +{_ng_w} ms", "同上"],
    ]
    add(table(["固定开销", "什么情况", "实测", "说明"], _wk_rows))

add("<h3>13.5 减少 walk 与交接的方案（已测）</h3>")
_FV = [("M* 2 卡（编码器同卡）", "两个节点·2 卡（基线）", MS_PALE), ("M* 合并节点·2 卡", "合并成一个节点·2 卡", MS),
       ("M* 3 卡（编码器独占）", "两个节点·3 卡", "#5b8db8"), ("M* 指令单独 walk·2 卡", "指令单独一个 walk·2 卡", "#c9a227"),
       ("M* 每帧一对 walk·2 卡", "每帧一对 walk·2 卡", "#b8b8b8")]
_FC = [("视频流+预热\n短指令", "vws+W", "short"), ("视频流+预热\n很长指令", "vws+W", "xlong"), ("realtime+预热\n短指令", "rt+W", "short"),
       ("realtime+预热\n很长指令", "rt+W", "xlong"), ("视频流不预热\n短指令", "vws", "short"), ("视频流不预热\n很长指令", "vws", "xlong")]
if FU:
    _fb, _ff = u("M* 2 卡（编码器同卡）", "vws+W", D=FU), u("M* 合并节点·2 卡", "vws+W", D=FU)
    _fbn, _ffn = u("M* 2 卡（编码器同卡）", "vws", D=FU), u("M* 合并节点·2 卡", "vws", D=FU)
    add('<div class="callout"><ul>'
        f'<li><b>编码与 Thinker 合成一个节点：有效。</b>同为 2 卡，很长指令视频流 + 预热 {_fb} → {_ff} ms，不预热 {_fbn} → {_ffn} ms；所有格子快 6–12 ms，答对数不变。比 3 卡也快。多路同时到达（同为 2 卡）中位数持平、最慢的那个早 {nz(dd(_px(SR, "vws+W", "0_0_0"), _px(SF, "vws+W", "0_0_0")))}–{nz(dd(_px(SR, "vws+W", "0_0_0_0_0_0"), _px(SF, "vws+W", "0_0_0_0_0_0")))} ms；中位数仍不如 3 卡。</li>'
        '<li><b>指令单独成 walk 再整步跳过：不做。</b>现在的做法已经是最好情况：指令和图在同一个 walk 里，命中的部分在 Thinker 里切掉，不多一个 walk，也不多一次前向。拆出来后，空 walk 也要付 walk 的固定开销；不预热时还要为指令末尾不满一页的零头单独跑一次前向。</li>'
        '<li><b>纯图像 walk：</b>就是合并节点之后的 prefill_vision（一个节点只算新帧和模板收尾），较早那帧的编码与 KV 都命中。</li></ul></div>')
    add(fig(grouped([c for c, _, _ in _FC], [(lab, col, [u(v, m, i, D=FU) for _, m, i in _FC]) for v, lab, col in _FV],
                    width=1100, height=340, ylabel="首 token 中位数（ms）"),
            "同一天（12-22）同一组卡依次跑，都是第四轮代码（A1、A2 开）。每格 3 个会话 × 19 次回答。2 卡 = Thinker 两张卡上计算（第 3 张卡只放只出文字时不运行的语音部分）；3 卡 = 编码器独占第 3 张卡。",
            f"{SRC['fuse']}/*/records.jsonl（scripts/chain_g6_fuse.sh 第 A 步；bench/fuse_summary.py）"))
    _rows = []
    for v, lab, _ in _FV:
        _rows.append([lab] + [cell(v, m, i, D=FU) for _, m, i in _FC])
    add('<details><summary>数字（点开）</summary>' + table(["首 token 中位数（ms）"] + [c.replace("\n", " ") for c, _, _ in _FC], _rows) + '</details>')
    add('<div class="grid"><div class="card"><h4>合并节点怎么做的（M* 补丁 F3，约 100 行）</h4><ul>'
        '<li>模型里 prefill_vision 只剩 Thinker 一个节点，输入直接是像素；视觉编码在 Thinker 的 prepare_inputs 里跑，两张 TP 卡各放一份编码器权重（每卡约 1.1 GB）、各算一份（同样的输入，结果一样，不用通信）。</li>'
        '<li>编码输出缓存照用（较早那帧不再编码）；注意力用 torch 自带的 SDPA 逐帧算，编码不捕获 CUDA 图。</li>'
        f'<li>交接剩 {hmed("ms-fused", "prep_gpu_e", "thk_gpu_s")} ms：编码内核还在 GPU 上跑时，CPU 已经在拼行、plan。代价是编码用的 eager 前向比捕获的 CUDA 图慢一点（nsys 下 {hmed("ms-fused", "prep_gpu_s", "prep_gpu_e")} 对 {hmed("ms-enc0", "enc_gpu_s", "enc_gpu_e")} ms），给编码也捕获 CUDA 图估计还能省 1–3 ms（未做）。</li></ul>'
        f'<p class="small">代码：{loc(f"{MS_SRC}/mstar/model/qwen3_omni/submodules.py", "class FusedVision")}；图 {loc(f"{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py", "if FUSE_VISION:   # F3: one node")}；开关 MSTAR_FUSE_VISION=1，配置 configs/g6final/mstar_fused_pcie.yaml。</p></div>'
        '<div class="card"><h4>代价</h4><ul>'
        f'<li>编码器不能再单独放卡：第 11 节 3 卡在多路同时到达时的优势（编码与 Thinker 在不同卡上并行）就没有了。3 路、6 路同时到达的中位数 {nz(_pm(SF, "vws+W", "0_0_0"))} / {nz(_pm(SF, "vws+W", "0_0_0_0_0_0"))} ms，3 卡 {nz(_pm(S3, "vws+W", "0_0_0"))} / {nz(_pm(S3, "vws+W", "0_0_0_0_0_0"))} ms（下表）。</li>'
        '<li>两张卡都算一遍编码：单路没有多花时间（两张卡同时算），多路时每张卡都要把所有请求的帧编码一遍。</li>'
        '<li>此模式下带图的 prefill 不在 KV 重建策略里：显存不够、请求被挤出时要整段重算（G6 没有遇到）。</li></ul></div></div>')
    _mcfg = [("1 路", "0"), ("3 路同时", "0_0_0"), ("3 路错开", "0_333_667"), ("4 路同时", "0_0_0_0"), ("6 路同时", "0_0_0_0_0_0")]
    _msys = [(S2, "合并节点·2 卡（最终）"), (SR, "两个节点·2 卡（同日重测）"), (S3, "两个节点·3 卡（12-21）"), ("vLLM-Omni 最终·2 卡", "vLLM-Omni·2 卡（12-21）")]
    if any(PHM.get((S2, "vws+W", c)) for _, c in _mcfg):
        def _pmv(sysname, c, k="med"):
            if k == "last":
                return round(max(prank(sysname, "vws+W", c) or [0])) or None
            return pm(sysname, "vws+W", c)
        add(table(["多路，视频流 + 预热，很长指令（首 token 中位数 / 最慢那路中位数，ms）"] + [a for a, _ in _mcfg],
                  [[lab] + [("—" if _pmv(sn, c) is None else str(_pmv(sn, c)) if c == "0" else f"{_pmv(sn, c)} / {_pmv(sn, c, 'last')}") for _, c in _mcfg] for sn, lab in _msys]))
        add(f'<p class="small">每格 3 个会话 × 每路 16 次回答；最慢那路 = 各路中位数里最大的。{SRC["fusemulti"]}（合并节点、2 卡同日重测）；3 卡和 vLLM-Omni 为第 11 节的数据（{SRC["phase"]}、{SRC["phase_n"]}）。</p>')
        _rk = lambda sn, c: " / ".join(str(round(x)) for x in prank(sn, "vws+W", c))
        add('<div class="grid"><div class="card"><h4>多路：同为 2 卡，合并节点怎么样</h4><ul>'
            f'<li><b>错开到达</b>：每个请求都等于单路，合并节点快 {nz(dd(_pm(SR, "vws+W", "0_333_667"), _pm(SF, "vws+W", "0_333_667")))} ms，和单路的差一样。</li>'
            f'<li><b>同时到达，中位数持平</b>：3 路 {nz(_pm(SR, "vws+W", "0_0_0"))} 对 {nz(_pm(SF, "vws+W", "0_0_0"))}、4 路 {nz(_pm(SR, "vws+W", "0_0_0_0"))} 对 {nz(_pm(SF, "vws+W", "0_0_0_0"))}、6 路 {nz(_pm(SR, "vws+W", "0_0_0_0_0_0"))} 对 {nz(_pm(SF, "vws+W", "0_0_0_0_0_0"))} ms（两个节点 对 合并节点）。</li>'
            f'<li><b>最慢的那个早</b>：3 路 {nz(_px(SR, "vws+W", "0_0_0"))} → {nz(_px(SF, "vws+W", "0_0_0"))}、4 路 {nz(_px(SR, "vws+W", "0_0_0_0"))} → {nz(_px(SF, "vws+W", "0_0_0_0"))}、6 路 {nz(_px(SR, "vws+W", "0_0_0_0_0_0"))} → {nz(_px(SF, "vws+W", "0_0_0_0_0_0"))} ms。</li></ul></div>'
            '<div class="card"><h4>出的顺序变了（推断）</h4><ul>'
            f'<li>3 路同时，各路中位数按到达先后：两个节点 {_rk(SR, "0_0_0")}，合并节点 {_rk(SF, "0_0_0")}，vLLM-Omni {_rk(SV, "0_0_0")} ms。</li>'
            '<li>两个节点时，Thinker 要等编码器一个一个交出结果，请求一个接一个进 Thinker。合并后像素直接进 Thinker 排队，第 1 个在算时第 2、3 个都已在队里，后两个几乎同时出，和 vLLM-Omni 的样子接近。这是按出的时间推断的，没有逐步日志验证。</li>'
            f'<li>和 3 卡比：中位数差 {nz(dd(_pm(SF, "vws+W", "0_0_0"), _pm(S3, "vws+W", "0_0_0")))}–{nz(dd(_pm(SF, "vws+W", "0_0_0_0_0_0"), _pm(S3, "vws+W", "0_0_0_0_0_0")))} ms，最慢的那个持平或更早（6 路 {nz(_px(S3, "vws+W", "0_0_0_0_0_0"))} 对 {nz(_px(SF, "vws+W", "0_0_0_0_0_0"))} ms）。多路看中位数时，编码器独占一卡仍是最好的放法。</li></ul></div></div>')
    add(table(["想法", "结果", "判断"], [
        ["编码与 Thinker prefill 放进同一个节点", f"单路快 6–12 ms（视频流 + 预热很长指令 {_fb} → {_ff} ms）；交接 {_tot2} → {hmed('ms-fused', 'prep_gpu_e', 'thk_gpu_s')} ms", "<span class='tag t-ok'>有效</span> 2 卡时用；3 卡多路仍是编码器独占一卡好"],
        ["给合并节点加 416、448 两个档位", "短、长指令首 token 快 4–5 ms，很长指令不变（10.4）", "<span class='tag t-ok'>有效</span> 已验证，报告里的最终版数据没有用"],
        ["指令单独成 walk 再整步跳过", f"拆开后预热 +{_sp_w} ms、不预热 +{_sp_n} ms；现在指令已在图像 walk 里 0 计算、不多 walk", "<span class='tag t-no'>不做</span> 现在就是“整步跳过”的最好情况"],
        ["相邻的图并成一组（一对 walk）", f"不并组（每帧一对 walk）慢 {_ng_w} ms", "<span class='tag t-ok'>已做</span>"],
        ["只出文字时不跑 Talker / Code2Wav", "walk_plan 返回空；vLLM-Omni 只部署 Thinker", "<span class='tag t-ok'>已做</span>"],
        ["较早那帧提前编码 + prefill", "预热已经做了（KV 和编码都命中）", "<span class='tag t-ok'>已做</span>"],
        ["交接期间先 plan、编码输出只传新帧 / GPU 直传", "不合并节点时能省 ②⑥⑦ 的一部分；合并后这些已和编码并行", "<span class='tag t-mid'>可做</span> 未测"],
        ["给合并节点里的编码捕获 CUDA 图", "eager 编码比捕获慢约 2–3 ms（nsys）", "<span class='tag t-mid'>可做</span> 未测"],
        ["一个会话只开一个长请求，新帧作为输入追加", "M* 已有两种会话原语（realtime 的 live_result_stream、Cosmos3 的 SessionStore），Qwen3-Omni 视频会话没接；推算单路 5–10 ms", "<span class='tag t-mid'>值得做</span> 未测"],
    ]))
    add(f'<p class="small">代码：长请求 {loc(f"{MS_SRC}/rust/server/src/realtime/conversation.rs", "async fn open(&mut self)")}；会话状态 {loc(f"{MS_SRC}/mstar/model/cosmos3/sessions.py", "class SessionStore")}；'
        f'指令单独 walk {loc(f"{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py", "if SPLIT_LEAD_TEXT and media[0] > 0")}（MSTAR_SPLIT_LEAD_TEXT=1，只为测量）。</p>')

# ================================================================== 六 其他
add('<div id="p7"></div>' + part("七", "其他"))
add(h2("s14", "14. 中途换指令"))
_sm = [("视频流\n预热", "vws+W"), ("视频流\n不预热", "vws"), ("realtime\n预热", "rt+W"), ("realtime\n不预热", "rt"), ("聊天", "chat-sys")]
_SW2 = "M* 合并节点·2 卡" if swr("M* 合并节点·2 卡", "vws+W") else None
_SW3 = "M* 两节点·3 卡" if swr("M* 两节点·3 卡", "vws+W") else MSF
_SWL = {_SW2: "M* 最终·2 卡", _SW3: "M* 两节点·3 卡" if _SW3 != MSF else "M* 第三轮最终·3 卡（12-17）", VOF: "vLLM-Omni 最终·2 卡"}


def _swv(v, m, k, instr="xlong"):
    r = swr(v, m, instr)
    return r["ttft"].get(k) if r else None


_swsys = [v for v in (_SW2, _SW3, VOF) if v]
if SW:
    _pal = {_SW2: ("#9cc5bf", COL2), _SW3: (MS_PALE, MS), VOF: (VO_PALE, VO)}
    add(fig(grouped([a for a, _ in _sm], [ser for v in _swsys for ser in ((f"{_SWL[v]} 平时", _pal[v][0], [_swv(v, m, "steady") for _, m in _sm]),
                                                                           (f"{_SWL[v]} 换上新指令后第 1 次", _pal[v][1], [_swv(v, m, "to_new") for _, m in _sm]))],
                    width=1060, height=340, ylabel="首 token 中位数（ms），换成约 3100 token 的新指令"),
            "第 7、14 次回答前只发新指令（不重发帧）。预热：换指令时立即用新指令算一遍，代价全部藏掉；不预热：新指令整段 prefill。"
            + ("M* 两种最终部署 12-22 测；" if _SW2 else "M* 为第三轮最终版（12-17）；") + "vLLM-Omni 为 12-17 改 realtime 之前的最终版（realtime 的数比现在高，换指令的代价不受影响）。",
            f"{SRC['sw7']}/（M*）、{SRC['switch']}/（vLLM-Omni）；bench/switch_summary.py"))
_swrows = []
for instr in INSTRS:
    first = True
    for m, mlab in [("vws+W", "视频流 + 预热"), ("vws", "视频流 不预热"), ("rt+W", "realtime + 预热"), ("rt", "realtime 不预热"), ("chat-sys", "聊天")]:
        for v in _swsys:
            r = swr(v, m, instr)
            if r:
                c = r["correct"]
                _swrows.append([INSTR_LAB[instr] if first else "", f"{_SWL[v]} {mlab}", r["ttft"].get("steady"), r["ttft"].get("to_new"), r["ttft"].get("back"),
                                f"{c['sw_follow'][0]}/{c['sw_follow'][1]}", f"{c['all'][0]}/{c['all'][1]}"])
                first = False
if _swrows:
    add('<details><summary>全部数字（点开）</summary>' + table(["指令", "做法", "平时", "换上新指令后", "换回 A 后", "换后跟随", "答对"], _swrows) + '</details>')
_mv = _SW2 or _SW3
_dn = lambda v: dd(_swv(v, "vws", "to_new"), _swv(v, "vws", "steady"))
add('<div class="grid"><div class="card"><h4>结论</h4><ul><li>只发新指令就立即生效：所有格子换后第一次都按新指令答（见表“换后跟随”）。</li>'
    '<li>预热把换指令的代价全部藏掉；换回用过的指令不多花时间（还在前缀缓存里）。</li></ul></div>'
    f'<div class="card"><h4>不预热时，新指令第一次要多付多少</h4><ul><li>视频流不预热、很长新指令：{_SWL[_mv]} 多 {nz(_dn(_mv))} ms，vLLM-Omni 多 {nz(_dn(VOF))} ms（换后第 1 次 − 平时）。</li>'
    '<li>推断：vLLM-Omni 每步最多 32768 token，新指令一步算完；M* 保持上游每步 1024，约 3700 token 分 4 步（13.2 的单步数据同理）。可以只对“未命中的大段”放宽预算（未做）。</li></ul></div></div>')

add(h2("s15", "15. 原生 M* 的崩溃与修复"))
add(fig(F.crash_seq_svg(), "原生 + 打开前缀缓存时，长指令第一次请求就让服务退出。最终版两处修复都在，每步预算保持 1024，全部会话没有出错。", "engine.py、micro_scheduler.py"))
_cr = [[INSTR_LAB[i], f"{CR[i]['s']}", f"{CR[i]['fail']}", S.esc(CR[i]["err"][:80]) or "—"] for i in INSTRS if i in CR]
add(table(["原生 + 前缀缓存（聊天接口）", "会话", "出错", "现象"], _cr or [["待测", "", "", ""]]))
_div = server_log_grep("ms-native-prefix", r"diverged|TP ranks", 1)
if _div:
    add(f'<p class="small">服务日志：<code>{S.esc(_div[0])}</code></p>')
add('<div class="grid"><div class="card"><h4>原因</h4><p>TP2 下非 0 号卡只能从“租约”拿前缀命中，租约是 0 号卡发这一步时才拿的、在量长度之后。所以分块时第 1 块按 0 命中切；发第 2 块时 0 号卡又租了一次，1 号卡已经存了第 1 块，接不住 → 两卡分叉。</p></div>'
    '<div class="card"><h4>两处修复（最终版都开）</h4><ul><li>一个 walk 的前缀命中只在第 1 块决定，后面的块不再租（4 行）。</li><li>0 号卡先拿租约再量长度，块从命中之后切起，分块照样命中（约 10 行）。</li></ul></div></div>')

add(h2("s16", "16. RTX 5880 调优表"))
add(table(["表", "M* 原生", "M* 最终", "vLLM-Omni 原生", "vLLM-Omni 最终"], [  # 不是性能比较
    ["Thinker MoE", _no.format("没有"), _ok.format("有") + " configs/kernel_tables", _no.format("没有"), _ok.format("有") + " configs/vllm_tuned"],
    ["Thinker 注意力", "不查表（FlashInfer）", "不查表", "不查表", "不查表"],
    ["编码器 ragged 注意力", _no.format("没有"), "没有：视觉 head_dim 72 在 sm_89 无可用候选", "—", "—"],
]))

add(h2("s17", "17. 下一步"))
add(table(["对象", "改动", "预期"], [
    ["M*", "Thinker allreduce 用 PCIe 专用实现；分组图像行的位置在主机上算（10.3）", "已做：视频流 + 预热 −3 至 −11 ms"],
    ["M*", "编码与 Thinker 合成一个节点（F3，10.4、13.5）", f"已做，最终·2 卡采用：同为 2 卡单路 {_rg(_dm(M2, MT2))} ms，交接 {nz(hmed('ms-enc0', 'enc_gpu_e', 'thk_gpu_s'))} → {nz(hmed('ms-fused', 'prep_gpu_e', 'thk_gpu_s'))} ms；多路同时到达最慢的那个早 {nz(dd(_px(SR, 'vws+W', '0_0_0'), _px(SF, 'vws+W', '0_0_0')))}–{nz(dd(_px(SR, 'vws+W', '0_0_0_0_0_0'), _px(SF, 'vws+W', '0_0_0_0_0_0')))} ms"],
    ["M*", "3 卡（两节点）时：交接期间先 plan、编码输出只传新帧 / GPU 直传（13.4）", "未做；可缩小 3 卡的单路差距，2 卡合并节点后已不需要"],
    ["M*", "合并节点里的视觉编码也捕获 CUDA 图", "推算 1–3 ms，未做"],
    ["M*", "2 卡多路同时到达：中位数仍高于 3 卡（第 11 节）", "要追平需让下一个请求的编码和当前请求的 Thinker 在同两张卡上重叠（例如编码放单独的 CUDA 流），未做"],
    ["M*", "未命中的大段放宽每步预算", "换指令（不预热）约 −100 ms"],
    ["M*", "档位按部署场景给（不只用 2 的幂）", "已验证（13.2）"],
    ["M*", "只出文字时编码器默认放空闲卡", "已验证：3 路明显更快（第 11 节）"],
    ["M*", "TP 前缀缓存修复合回上游", "多卡上“指令只发一次”才可用"],
    ["M*", "视频会话改成一个长请求（13.5）", "推算单路 5–10 ms；图形式独有"],
    ["vLLM-Omni", "realtime 回送条目不带图、图像条目到达即解码、会话大小按条目缓存、关压缩（第 7 节）", "已做：realtime + 预热追上视频流，值得提给上游"],
    ["vLLM-Omni", "多路同时到达时不把几个 prefill 并成一批，改为一个接一个（限制每步 token 数 384 / 512）", "已测，不做：拆不干净；拆开后相邻约 80–110 ms，中位数最多低 12 ms，最慢的那个晚 40–130 ms（11.2）"],
    ["vLLM-Omni", "视觉编码与 Thinker prefill 跨请求重叠（下一个请求的编码和当前请求的 prefill 同时做）", "M* 一个接一个时相邻约 55–60 ms 的原因（推断）；vLLM-Omni 要做需把编码器拆成单独实例，未测"],
    ["vLLM-Omni", "realtime 条目处理移到单独的接收任务", "剩余约 5 ms（第 7 节）"],
    ["vLLM-Omni", "视频流回答后取走帧、realtime 只渲染一遍", "本研究补丁已验证，值得提给上游"],
]))

add(h2("s18", "18. 附录：代码位置、数据、复现"))
add(table(["内容", "位置"], [
    ["vLLM-Omni 视频流会话层", f"{loc(f'{VO_SRC}/video_stream_base.py', 'async def handle_session(')}（帧 {loc(f'{VO_SRC}/video_stream_base.py', 'elif msg_type == \"video.frame\":')}、提问 {loc(f'{VO_SRC}/video_stream_base.py', 'async def _start_query_turn(')}、预热 {loc(f'{VO_SRC}/video_stream_base.py', 'def _maybe_start_warmup(')}）"],
    ["vLLM-Omni realtime 会话层", f"{loc(f'{VO_SRC}/realtime/connection.py', 'async def _handle_response_create(')}、{loc(f'{VO_SRC}/realtime/connection.py', 'async def _handle_item_create(')}、{loc(f'{VO_SRC}/realtime/connection.py', 'async def _build_full_prompt(')}"],
    ["vLLM-Omni WebSocket 压缩开关", loc(f"{VO_SRC}/api_server.py", "disable_websocket_compression")],
    ["M* 视频流 / realtime", f"{loc(f'{MS_SRC}/rust/server/src/video_session.rs', 'async fn serve_vws(')}、{loc(f'{MS_SRC}/rust/server/src/video_session.rs', 'async fn serve_rt(')}；路由 {loc(f'{MS_SRC}/rust/server/src/main.rs', '/v1/video/chat/stream')}"],
    ["M* 提示 → walk", f"{loc(f'{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py', 'def _thinker_steps(')}、{loc(f'{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py', 'def walk_plan(')}"],
    ["M* 前缀切除", loc(f"{MS_SRC}/mstar/engine/engine.py", "def _skip_cached_prefix(")],
    ["客户端", "bench/instr_once.py（--mode chat-sys / rt / vws；--prewarm；--switch）"],
]))
add(table(["补丁", "内容", "开关（不开 = 上游）"], [
    ["patches/g6final/mstar-v0.3.0-final.patch（10 文件，+1236 行）", "视频流 / 半双工 realtime / 预热；编码器输出缓存；相邻图合成；文件记忆、预处理缓存；分词缓存；TP2 前缀两处修复；Talker 不建图（5880 启动用）",
     "MSTAR_ENCODER_CACHE_MB、MSTAR_GROUP_IMAGES、MSTAR_MEDIA_KEYS、MSTAR_PREPROCESS_CACHE_MB、MSTAR_TOKEN_CACHE、MSTAR_F1、MSTAR_F2、MSTAR_SPEECH_NODES_EAGER"],
    ["patches/g6final/mstar-v0.3.0-round6.patch（12 文件，相对上游的完整差异 = M* 最终版代码）", "上面全部 + 第四轮 A1、A2 + 第六轮：编码与 Thinker 合成一个节点（F3，最终·2 卡用）、指令单独 walk（F4，只为测量）", "MSTAR_A2、MSTAR_FUSE_VISION（+ configs/g6final/mstar_fused_pcie.yaml）、MSTAR_SPLIT_LEAD_TEXT"],
    ["patches/g6final/vllm-omni-v0.34.0-final6.patch（4 文件，+346 行，含 BAGEL 一处无关改动）", "视频流 consume_frames / history_messages / prewarm；realtime single_render / prewarm，以及第 7 节的 decode_on_arrival / slim_echo / size_cache", "会话字段；--disable-websocket-compression（上游已有）"],
    ["patches/g6final/vllm-omni-v0.34.0-final.patch（3 文件，+118 行）", "改 realtime 之前的版本（12-17 的数据）", "会话字段"],
    ["配置", "configs/g6final/（mstar_fused_pcie = M* 最终·2 卡，mstar_final_pcie = M* 两节点·3 卡，mstar_final_enc0_pcie = 两节点·2 卡对照；mstar_native、mstar_native_prefix）、configs/kernel_tables、configs/vllm_tuned", ""],
]))
add(table(["数据", "目录", "脚本"], [
    ["单路", f'{SRC["final7"]}（M* 最终与对照，12-22）、{SRC["single"]}（原生，12-17）、{SRC["handoff"]}（M* 第四轮，10.3）、{SRC["rt6"]}（vLLM-Omni 最终，12-21）', "scripts/chain_g6_final7.sh（第 A 步）；scripts/run_g6_final_cuda.sh（STATE=vo-final6）"],
    ["realtime 改动拆分（单路，逐段计时）", f'{SRC["rt6diag"]}', "scripts/chain_g6_rt6_diag.sh + scripts/probes/g6_vo_iface2.py；临时计时代码见 results/g6-rt6/diag-full.diff"],
    ["多路（受控相位）", f'{SRC["phase"]}、{SRC["phase_n"]}、{SRC["phase6"]}', "scripts/run_g6_phase_multi_cuda.sh；bench/phase_multi_summary.py、bench/phase_stats_rank.py"],
    ["多路逐请求计时", f'{SRC["rt6multidiag"]}', "scripts/chain_g6_rt6_diag2.sh + scripts/probes/g6_multi_diag.py"],
    ["异步调度 A/B", "results/g6-rt6-async", "scripts/chain_g6_rt6_async.sh（configs/qwen3omni_vllm_omni_thinker_async.yaml）"],
    ["每步 token 上限、并发上限（11.2）", "results/g6-rt6-b384、g6-rt6-b512、g6-rt6-s8、g6-rt6-b384-single", "scripts/chain_g6_b384_multi.sh、chain_g6_b384_single.sh、chain_g6_s8.sh；scripts/probes/g6_step_pack.py"],
    ["交接逐段（nsys）、合并节点、指令单独 walk、每帧一对 walk（13.4、13.5）", f'{SRC["fuse"]}（单路）、{SRC["nsys_r6"]}（nsys）、{SRC["fusemulti"]}（多路）', "scripts/chain_g6_fuse.sh；scripts/probes/g6_handoff_nsys.py；bench/fuse_summary.py"],
    ["3 路（旧，随机到达）", SRC["multi"], "scripts/run_g6_final_multi_cuda.sh"],
    ["换指令", f"{SRC['sw7']}（M* 最终，12-22）、{SRC['switch']}（vLLM-Omni 与 M* 第三轮，12-17）", "scripts/chain_g6_final7.sh（第 D 步）、run_g6_final_switch_cuda.sh"],
    ["nsys", f"{SRC['nsys_r6']}（M* 最终三种部署，phases.json）、{SRC['nsys']}、{SRC['nsys_final']}（第三轮与 vLLM-Omni）", "scripts/run_g6_nsys_cuda.sh；scripts/probes/nsys_turns.py、nsys_phases.py"],
    ["vLLM-Omni 视频流 / realtime 分段", "results/g6-vo-iface、g6-vo-iface-nodeflate、g6-vo-iface-rtitem", "scripts/run_g6_final_cuda.sh（VO_SHIM=count DIAG=1）+ scripts/probes/g6_vo_iface.py；临时计时代码见各目录 diag-full.diff"],
    ["M* walk 计时", f"{SRC['final7']}/ms-fused/walks.json（3.4）", "scripts/probes/g6_final_mstar_walks.py"],
    ["单步 prefill", f"results/g6-final-stepcost/{M}", "scripts/run_g6_step_cost_buckets_cuda.sh、run_g6_step_cost_vllm_tuned_cuda.sh"],
    ["A/B", SRC["ab"], "scripts/run_g6_final_cuda.sh（STATE=ms-final-nccl / ms-final-syncenc）"]]))
add('<p class="small">旧编号对照（只为对上以前的文档）：接口 = C7 + C8；编码器输出缓存 = M1；相邻图合成 = M3；预处理缓存 / 文件记忆 = M3b / M4；MoE 表 = K1；前缀修复 = F1 / F2；'
    'vLLM-Omni 视频流字段 = V4、换指令 = V3、realtime 字段 = V5。第二轮页面：old/g6_deep_dive_round2.html。</p>')
