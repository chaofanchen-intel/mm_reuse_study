# 本文件由 build.py 用 exec 载入（共享 build.py 的全局变量：U、MU、AB、PH、SW、CR、helpers）。
# 结构：一 结论 → 二 场景与接口（是什么、怎么传）→ 三 原生 → 最终版 → 四 结果与原因 → 五 图形式 → 六 其他 → 附录。
import figs_iface as FI  # noqa: E402

# ================================================================== 额外数据
IF = load_json("results/g6-vo-iface/5880/vo-final/iface.json")            # vLLM-Omni 视频流 / realtime 分段（计时版）
IFN = load_json("results/g6-vo-iface-nodeflate/5880/vo-final/iface.json")  # 同上，关 WebSocket 压缩
IFR = load_json("results/g6-vo-iface-rtitem/5880/vo-final/iface.json")     # realtime 条目级计时
WK = load_json(f"{SRC['single']}/ms-final/walks.json")                       # M* 最终版 --log-stats 的 walk 计时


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
_fx = {v: (X[(v, "vws")] - X[(v, "vws+W")], 2 * X[(v, "vws+W")] - X[(v, "vws")]) if X[(v, "vws")] and X[(v, "vws+W")] else (None, None) for v in (MSF, VOF)}
IW, IR = IF.get("vws+W", {}), IF.get("rt+W", {})
_vgap = diff(X[(VOF, "rt+W")], X[(VOF, "vws+W")])

# ================================================================== 头部 + 目录
add('<div class="hero"><h1>G6：指令只发一次、之后只推帧——M* 与 vLLM-Omni 的接口、结果与原因</h1>'
    '<p class="meta">2026-12-17 至 12-18 全部重测 · RTX 5880 Ada · Qwen3-Omni（只出文字）· 两边各分“原生”（上游）和“最终版”（本研究改过）· 卡数对等：M* 2 卡（编码器与 Thinker 同卡）对 vLLM-Omni 2 卡，另给 M* 3 卡（编码器独占一卡）</p></div>')
TOC = [("p1", "一　结论", []),
       ("p2", "二　场景与接口", [("s1", "1. 场景与测法"), ("s2", "2. 会话接口的消息格式与触发方式"),
                                       ("s3", "3. 各接口的完整流程与定位（时序图 + 代码）"), ("s4", "4. 每次回答的计算量"), ("s5", "5. 接口的模型适用范围")]),
       ("p3", "三　原生 → 最终版", [("s6", "6. 部署与改动")]),
       ("p4", "四　结果与原因", [("s7", "7. 单路结果"), ("s8", "8. vLLM-Omni 视频流与 realtime 的耗时差异"),
                           ("s9", "9. 预热后首 token 的时间构成"), ("s10", "10. GPU 时间线与 M* 的优化（第三、四轮）")]),
       ("p5", "五　图形式", [("s11", "11. G6 的收益来源与 M* 的 walk 结构"), ("s12", "12. 图形式的价值，以及每次回答的固定开销")]),
       ("p6", "六　其他", [("s13", "13. 中途换指令"), ("s14", "14. 原生 M* 的崩溃与修复"), ("s15", "15. RTX 5880 调优表"),
                       ("s16", "16. 下一步"), ("s17", "17. 附录：代码位置、数据、复现")])]
add('<div class="toc card"><h4>目录（先结论，再接口与流程，再结果与原因，最后图形式）</h4><ol style="list-style:none;padding-left:0">'
    + "".join(f'<li><a href="#{i}"><b>{t}</b></a><ul>' + "".join(f'<li><a href="#{a}">{b}</a></li>' for a, b in subs) + "</ul></li>" for i, t, subs in TOC)
    + "</ol></div>")


def kpi(label, a, b, sub=""):
    if a is None or b is None:
        return f'<div class="kpi"><div class="l">{label}</div><div class="v">待测</div></div>'
    d = a - b
    tag = (f"<span class='tag t-ok'>M* 快 {-d} ms</span>" if d < 0 else (f"<span class='tag t-no'>M* 慢 {d} ms</span>" if d > 0 else "<span class='tag'>持平</span>"))
    return (f'<div class="kpi"><div class="l">{label}</div><div class="v"><span class="ms">{a}</span> <span class="small">对</span> '
            f'<span style="color:{VO}">{b}</span> <span class="small">ms</span></div><div>{tag}</div><div class="small">{sub}</div></div>')


# ================================================================== 一 结论
add('<div id="p1"></div>' + part("一", "结论", "数字均为很长指令（约 3100 token）、稳态首 token 中位数；卡数对等：M* 2 卡对 vLLM-Omni 2 卡，另列 M* 3 卡"))
_k3 = lambda m: f"M* 3 卡 {X[(MSF, m)]}" if X[(MSF, m)] else ""
_k3m = lambda m: f"M* 3 卡 {MUL[(MSF, m)]}" if MUL[(MSF, m)] else ""
add('<div class="grid4">'
    + kpi("单路 · 视频流 + 预热", u(M2, "vws+W"), X[(VOF, "vws+W")], f"M* 2 卡 / vLLM-Omni 2 卡；{_k3('vws+W')}")
    + kpi("单路 · realtime + 预热", u(M2, "rt+W"), X[(VOF, "rt+W")], f"M* 2 卡 / vLLM-Omni 2 卡；{_k3('rt+W')}")
    + kpi("3 路 · 视频流 + 预热", MUL[(M2, "vws+W")], MUL[(VOF, "vws+W")], f"M* 2 卡 / vLLM-Omni 2 卡；{_k3m('vws+W')}")
    + kpi("3 路 · 聊天接口", MUL[(M2, "chat-sys")], MUL[(VOF, "chat-sys")], f"M* 2 卡 / vLLM-Omni 2 卡；{_k3m('chat-sys')}")
    + '</div>')
_c0 = ["单路\n视频流+预热", "单路\nrealtime+预热", "单路\n聊天", "3 路\n视频流+预热", "3 路\nrealtime+预热", "3 路\n聊天"]
_hm = ("vws+W", "rt+W", "chat-sys")
add(fig(grouped(_c0, [("M* 最终·2 卡", "#134e4a", [u(M2, m) for m in _hm] + [MUL[(M2, m)] for m in _hm]),
                      ("M* 最终·3 卡", MS, [X[(MSF, m)] for m in _hm] + [MUL[(MSF, m)] for m in _hm]),
                      ("vLLM-Omni 最终·2 卡", VO, [X[(VOF, m)] for m in _hm] + [MUL[(VOF, m)] for m in _hm])],
                width=1060, height=330, ylabel="稳态首 token 中位数（ms），很长指令"),
        "同一接口、同一客户端，两边都是最终版。单路：视频流 + 预热 M* 略快，realtime M* 明显快；3 路：M* 每个接口都快。单路、3 路都是第四轮代码，M* 与 vLLM-Omni 3 路同日重测。",
        f"{SRC['handoff']}（M* 单路）、{SRC['single']}（vLLM-Omni 单路）、{SRC['multi']}（3 路）"))
_concl = [
    ("卡数对等：单路 M* 略快或持平，多路 M* 赢", (lambda sh, lg: f"各 2 卡、很长指令：视频流 + 预热 M* {u(M2, 'vws+W')}、vLLM-Omni {X[(VOF, 'vws+W')]} ms；realtime + 预热 {u(M2, 'rt+W')} 对 {X[(VOF, 'rt+W')]} ms；聊天 {u(M2, 'chat-sys')} 对 {X[(VOF, 'chat-sys')]} ms。"
        f"短、长指令的视频流 + 预热 M* 仍慢 {sh} / {lg} ms（第 7 节）。3 路同时跑，视频流 + 预热 M* 2 卡 {MUL[(M2, 'vws+W')]}、3 卡 {MUL[(MSF, 'vws+W')]}、vLLM-Omni 2 卡 {MUL[(VOF, 'vws+W')]} ms（第 12.6 节）。")(
        u(M2, "vws+W", "short") - u(VOF, "vws+W", "short"), u(M2, "vws+W", "long") - u(VOF, "vws+W", "long"))),
    ("第四轮：M* 的 allreduce 与准备输入", (lambda h, e: f"同日同卡视频流 + 预热短 / 长 / 很长指令 {' / '.join(str(h('M* 最终', i)) for i in INSTRS)} → "
        f"{' / '.join(str(h('M* 最终+PCIe allreduce+主机算位置', i)) for i in INSTRS)} ms（allreduce 换 PCIe 专用实现、图像位置在主机上算），vLLM-Omni {' / '.join(str(u(VOF, 'vws+W', i)) for i in INSTRS)} ms。"
        + (f"卡数对等（只用 2 张卡计算）再快一些：{' / '.join(str(e(i)) for i in INSTRS)} ms。" if e('short') else "") + "（第 10.3 节）")(
        lambda k, i: (HO.get((k, "vws+W", i)) or {}).get("steady"),
        lambda i: (HO.get(("M* 卡数对等版（编码器同卡+PCIe allreduce+主机算位置）", "vws+W", i)) or {}).get("steady"))),
    ("vLLM-Omni 视频流比 realtime 快，差在进引擎之前", f"预热后两者都只新算约 {r0(IW.get('new'))} token、引擎里同为约 {r0(IW.get('sched->first'))} ms；realtime 每帧要把整张图回送两遍（WebSocket 还要压缩），触发要排在它后面，再加上回答时才渲染和处理图（第 8 节）。"),
    ("预热后的 120 ms 由什么构成", f"首 token ≈ 固定约 {_fx[MSF][1]} ms + 每帧约 {_fx[MSF][0]} ms（M*）。预热只挪走较早那帧；固定部分中，MoE 层每次前向把权重从显存读入计算单元一遍就要约 30 ms（第 9 节）。"),
    ("G6 就是 KV 复用", "指令 0 计算、语音分区不跑、较早那帧不重算，两边都做到了。M* 没有单独的“文本 walk”可跳：指令和帧在同一个 prefill_vision 步里（第 11 节）。"),
    ("图形式的价值在放置，代价在固定开销", f"编码器放哪张卡、CUDA 图档位都是配置：3 路时编码器单独放卡明显赢（视频流 + 预热 {MUL[(MSF, 'vws+W')]} 对同卡 {MUL[(M2, 'vws+W')]}），单路则同卡不慢（{u(M2, 'vws+W')} 对 {u(MSF, 'vws+W')}）。代价是两个节点之间的交接，每次回答 GPU 空闲 12–15 ms（第 10、12 节）。"),
    ("原生 M* 不能直接用", f"原生只有聊天接口、不开前缀缓存（很长指令 {XN['ms_chat']} ms）；打开前缀缓存后长指令崩溃，最终版修好（第 14 节）。"),
]
add('<div class="grid">' + "".join(f'<div class="card"><h4>{a}</h4><p>{b}</p></div>' for a, b in _concl) + '</div>')

# ================================================================== 二 场景与接口
add('<div id="p2"></div>' + part("二", "场景与接口", "是什么、怎么传、每次回答算了什么"))
add(h2("s1", "1. 场景与测法"))
add(fig(F.pacing_svg(), "第 i 帧在 i × 0.5 s 到；第一次提问在 0.5 s（第 2 帧到时），之后每秒一次，每次正好 2 帧。", "bench/instr_once.py（--start 0.5；frame_at = i / fps）"))
add(table(["项", "设置"], [
    ["场景", "第一次发指令；之后客户端只推帧（每秒 2 帧）；每秒回答一次，只看上次回答之后新到的 2 帧；换指令时只发新指令"],
    ["画面与问题", "640×480 JPEG（约 75 KB）；每秒换一种颜色；问“最新一帧是什么颜色”；max_tokens 8，temperature 0"],
    ["指令长度", "短 / 长 / 很长 ≈ 20 / 800 / 3100 token（系统提示 + 任务说明）"],
    ["首 token 计时", "从触发那一刻（realtime：response.create 发出；视频流：video.query 发出；聊天：请求发出）到第一个文字增量"],
    ["稳态", "每个会话去掉第一次回答，其余取中位数；每格 2–3 个会话 × 20 次回答"],
    ["卡", "vLLM-Omni 2 卡（Thinker TP2，视觉编码在 Thinker 模型里）。M* 两种部署：<b>2 卡</b>（卡数对等：Thinker TP2，编码器与 Thinker rank 0 同卡，第 3 卡只放只出文字时不运行的语音部分，不参与计算）；<b>3 卡</b>（编码器独占第 3 卡）。M* 原生：编码器与 Thinker rank 0 同卡。“最终版”的单路、3 路数据都是第四轮代码（12-18 测）。"],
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
add(fig(FI.seq_vo_vws(IW), f"最终版（预热、回答后取走帧）。图中毫秒数是本轮计时版的中位数（很长指令，{IW.get('n', '?')} 次回答）。帧到达时就在线程里解码，回答时图已经是 PIL。",
        "results/g6-vo-iface/5880/vo-final（diag.log + shim.log）"))
add(excerpt(f"{VO_SRC}/video_stream_base.py", "if frame_data not in frame_pil_cache and frame_data not in frame_ready:", 9, hl=("to_thread", "md5"), title="帧一到就在线程里解码"))
add(excerpt(f"{VO_SRC}/video_stream_base.py", 'request_id = f"video-{uuid.uuid4().hex[:12]}"', 21, hl=("_cancel_warmup()", "consume_frames", "frame_buffer.clear()"), title="提问：取消预热、取走帧"))
add(excerpt(f"{VO_SRC}/video_stream_base.py", "def _build_frame_image_parts(", 21, hl=('"image_pil"',), title="提示里的图是已解码的 PIL"))
add("<h3>3.3 vLLM-Omni realtime /v1/realtime</h3>")
add(fig(FI.seq_vo_rt(IR), f"最终版（预热、只渲染一遍）。红色：每个图像条目都把整张图回送两遍；提问要排在最后那帧的处理之后。图中毫秒数为计时版中位数（{IR.get('n', '?')} 次回答）。",
        "results/g6-vo-iface/5880/vo-final"))
add(excerpt(f"{VO_SRC}/realtime/connection.py", "async def _handle_item_create(", 21, hl=("_send_conversation_item_added_and_done", "_mm_start_warm"), title="图像条目：回送 + 预热"))
add(excerpt(f"{VO_SRC}/realtime/connection.py", "async def _send_conversation_item_added_and_done(", 17, hl=('"item": item_data',), title="回送的是整条消息（含图片 base64）"))
add(excerpt(f"{VO_SRC}/realtime/connection.py", "had_active_response = s.active_response is not None", 40, hl=("_mm_cancel_warm", "_build_full_prompt"), title="response.create：取消预热、渲染整段会话"))
add("<h3>3.4 M* 视频流 / realtime（最终版补丁新增，协议与 vLLM-Omni 相同）</h3>")
_wk = lambda k: WK.get(k, {})
_mst = {"front": _wk("vws+W:xlong").get("timeline_ms", {}).get("recv → preprocess done"),
        "enc": _wk("vws+W:xlong").get("walk_all_ms", {}).get("vision_encoder/prefill_vision"),
        "thk": _wk("vws+W:xlong").get("walk_all_ms", {}).get("Thinker/prefill_vision")}
add(fig(FI.seq_ms(_mst, "vws"), "M* 视频流（预热、取走帧）。会话层在 Rust 前端；解码、模板、分词在独立的 data worker 进程；编码器和 Thinker 是图上两个节点。毫秒数来自 M* 的请求时间线（--log-stats）。",
        f"{SRC['single']}/ms-final/server/request_stats.log → walks.json（scripts/probes/g6_final_mstar_walks.py）"))
add(fig(FI.seq_ms({"front": _wk("rt+W:xlong").get("timeline_ms", {}).get("recv → preprocess done"), "enc": _wk("rt+W:xlong").get("walk_all_ms", {}).get("vision_encoder/prefill_vision"),
                   "thk": _wk("rt+W:xlong").get("walk_all_ms", {}).get("Thinker/prefill_vision")}, "rt"),
        "M* realtime：消息和 vLLM-Omni 相同，但回送的条目只带 id、不带图；所以 M* 的 realtime 和视频流几乎一样快。", f"{MS_SRC}/rust/server/src/video_session.rs"))
add(excerpt(f"{MS_SRC}/rust/server/src/video_session.rs", '"video.frame" => {', 26, nth=2, hl=("warm.start", "warm.stop", "std::mem::take", "submit("), title="M* 视频流：帧、提问"))
add(excerpt(f"{MS_SRC}/rust/server/src/video_session.rs", "items.push(RtItem { id: id.clone()", 8, hl=('"status": "completed"',), title="M* realtime：回送只带 id"))
add(f'<p class="small">M* 上游 /v1/realtime 只收音频（{loc(f"{MS_SRC}/rust/server/src/realtime/conversation.rs", "takes only a user message of input_audio parts")}），所以 realtime 半双工是补丁新加的，'
    f'走 /v1/realtime?duplex=0（{loc(f"{MS_SRC}/rust/server/src/realtime/mod.rs", "duplex")}）。补丁还加了一个服务端自己数帧、凑满 2 帧就回答的 /v1/video/stream，本轮对比不用。</p>')
add("<h3>3.5 并排对比</h3>")
add(table(["", "vLLM-Omni 视频流", "vLLM-Omni realtime", "M* 视频流 / realtime", "聊天接口"], [
    ["上游有没有", "有（原生预热总开）", "有（无预热）", "<span class='tag t-no'>没有</span> 补丁新增", "有"],
    ["指令放在哪", "config.system_prompt", "s.config.instructions", "Rust 会话结构体", "每次请求里"],
    ["帧存成什么", "缓冲 + 线程里预解码的 PIL", "会话里一条消息（base64 字符串）", "data URL 列表", "—"],
    ["帧到达时做什么", "解码 + 预热（max_tokens 1）", "<b>回送两遍整图</b>；最终版预热", "预热（max_tokens 1）", "—"],
    ["谁触发回答", "客户端 video.query", "客户端 response.create", "同左两列", "请求本身"],
    ["旧帧怎么不参与", "原生：滑动缓冲（帧错位）；最终版：回答后取走", "客户端发 conversation.item.delete", "取走 / delete", "—"],
    ["提示结构", "原生：[指令] + [最近 2 轮问答] + [2 帧]；最终版：[指令] + [2 帧]", "[指令] + [图] × 2", "[指令] + [2 帧]", "[指令] + [2 帧]"],
    ["图在哪一步解码", "帧到达时（线程）", "回答时（渲染 + 处理器）", "data worker（文件记忆，较早那帧预热时已做）", "回答时"],
    ["预热是否生效", "原生：只省解码和编码，KV 对不上；最终版：是", "最终版：是", "是", "没有预热"],
]))

add("<h3>3.6 realtime 与视频流：两个接口的定位</h3>")
add(table(["", "realtime /v1/realtime", "视频流 /v1/video/chat/stream"], [
    ["协议来源", "OpenAI Realtime API（兼容 OpenAI 的 SDK 和客户端）", "vLLM-Omni 自定义（M* 最终版沿用同一协议）"],
    ["设计面向", "通用多轮对话：语音为主，也可插入文字、图片条目", "连续摄像头画面：帧持续到达，随时对“最近几帧”提问"],
    ["会话里存什么", "一串对话条目（用户消息、模型回答）；<b>客户端</b>负责增删（本测试每次回答后 conversation.item.delete 删旧帧）", "<b>服务端</b>的帧缓冲：最多 max_frames 帧，满了丢最老的；最终版回答后取走"],
    ["何时回答", "客户端发 response.create；语音输入时也可由服务端检测说话结束自动触发", "客户端发 video.query；子类可设置按帧自动触发"],
    ["帧的专门处理", "无：图像只是一种条目内容，回答时才解码", "到达即在线程里解码；相似帧过滤（EVS）；按内容去重；预热"],
    ["回给客户端", "每个条目回送 conversation.item.added / done（协议规定）", "可选的 video.frame.ack（几十字节）"],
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
add(fig(FI.token_rows_svg(_tok), "很长指令时一次回答的提示约 3768 token。斜线 = 前缀缓存命中、不算；色块 = 这次要算的 token。预热后两边都只新算较新那一帧（约 300 token）。",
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
add(fig(F.deploy_svg(), "M* 最终版的编码器放哪张卡由配置里的 ranks 决定：mstar_final.yaml 放 rank 2（3 卡），mstar_final_enc0.yaml 放 rank 0（2 卡）。本报告两种都测了。", "configs/g6final/mstar_final.yaml、mstar_final_enc0.yaml、mstar_final_pcie.yaml、mstar_final_enc0_pcie.yaml"))
_no, _ok = "<span class='tag t-no'>{}</span>", "<span class='tag t-ok'>{}</span>"
add("<h3>M* 最终版相对原生：改了什么、为什么、效果</h3>")
_scv = lambda t, k: SC[t][k][0] if SC.get(t) and k in SC[t] else None
_g2 = (_scv("mstar-native", ("image", 2)) - _scv("mstar-native", ("image", 1)), _scv("mstar-final", ("image", 2)) - _scv("mstar-final", ("image", 1))) if all(SC.values()) else None
_b1 = (_scv("mstar-native", ("image", 1)), _scv("mstar-final", ("image", 1))) if all(SC.values()) else None
add(table(["类别", "做了什么", "为什么 / 效果", "开关（代码位置）", "轮次"], [
    ["接口", "视频流 /v1/video/chat/stream、半双工 /v1/realtime?duplex=0，协议与 vLLM-Omni 相同", "原生只有聊天接口，realtime 只收音频；有了才能用同一个客户端做本场景", "路由总在（rust/server/src/video_session.rs）", "2"],
    ["复用", "预热：较早那帧一到就算 [指令 + 该帧]（max_tokens 1）", "回答时只新算较新那帧；省约一帧的时间（第 9 节，约 40 ms）", "会话字段 prewarm", "2"],
    ["复用", "编码器输出按图像内容缓存；存储用预先分配的锁页内存 + 异步拷贝", "预热编过的帧，回答时不再编码；存储单次约 5 ms → 0.2 ms（端到端在噪声内）", "MSTAR_ENCODER_CACHE_MB（--encoder-cache-mb）；MSTAR_ENCODER_CACHE_SYNC=1 回到同步", "2、3"],
    ["复用", "处理过的图像文件按内容记住 + 预处理缓存（像素 bf16）", "较早那帧回答时不再解码、处理", "MSTAR_MEDIA_KEYS、MSTAR_PREPROCESS_CACHE_MB、MSTAR_MAX_MEDIA_FILES", "3"],
    ["复用", "指令分词缓存：系统块（第一个用户轮之前）的分词结果缓存", "原生每次整段分词约 6 ms，之后只分后面的部分（逐 token 校验一致）", "MSTAR_TOKEN_CACHE=1", "3"],
    ["正确性", "TP2 分块 prefill 的前缀缓存修复：前缀只在第 1 块决定；TP leader 先租前缀再量长度", "原生打开前缀缓存后长指令崩溃（第 14 节）；修后不崩，分块请求也能命中", "MSTAR_F1（默认开）、MSTAR_F2=1；engine.py、micro_scheduler.py", "2"],
    ["计算量", "相邻的图并成一组：一次编码、一次 prefill", ("原生每张图一对 walk，2 张图比 1 张多 %s ms；并组后只多 %s ms（12.2）" % _g2) if _g2 else "2 张图的额外开销大幅下降（12.2）", "MSTAR_GROUP_IMAGES=16", "3"],
    ["计算量", "CUDA 图档位贴步长：Thinker 加 320/384/640/704/768，视觉编码加 1280/2560", ("原生档位是 2 的幂（312→512、1200→2048 要补齐）；1 张图 %s → %s ms（12.2）" % _b1) if _b1 else "少补齐（12.2）", "配置 prefill_token_buckets", "3"],
    ["计算量", "RTX 5880 的 MoE 分块表", "MoE prefill 快约 40%；原生没有这张表", "MSTAR_KERNEL_TABLES=configs/kernel_tables", "3"],
    ["同步", "Thinker 的 TP allreduce 换 FlashInfer 的 PCIe IPC 实现，包成自定义算子，CUDA 图里也能用", "两卡之间只有 PCIe：每次回答 allreduce 约 12–18 → 8.8 ms；端到端 −3 至 −11 ms（10.3）", "配置 tp_allreduce: pcie_ipc（mstar/distributed/all_reduce.py）", "4"],
    ["同步", "分组图像行的 MRoPE 位置在主机上一次算好、一次拷到 GPU", "原来每张图几次 .item() 同步和十几个小核；端到端 −1 至 −5 ms，结果逐位相同（10.3）", "MSTAR_A2=1（qwen3_omni/submodules.py）", "4"],
    ["部署", "编码器放哪张卡：只是配置里 node_groups 的 ranks", "放 rank 2（3 卡）：多路时编码与 Thinker 并行；放 rank 0（2 卡）：单路略快，卡数与 vLLM-Omni 对等，但 rank 0 少捕获几档 CUDA 图（12.3）", "mstar_final.yaml / mstar_final_enc0.yaml（代码没写死）", "3、4"],
    ["部署", "Talker / Code2Wav 不建 CUDA 图；Thinker KV 池 1024 页", "只为在 48 GB 的 5880 上能启动（原生也要开），与本场景无关", "MSTAR_SPEECH_NODES_EAGER=1；max_num_pages: 1024", "2"],
]))
add('<p class="small">“轮次”：第几轮加入（细节见附录与 patches/g6final/README.md）。每一项的开关关掉就回到上游行为。2 卡部署时第 3 张卡仍放着不运行的 Talker / Code2Wav 权重，只出文字时不参与计算；能否把它们整个去掉没有测。</p>')
add("<h3>vLLM-Omni</h3>")
add(table(["方面", "原生", "最终版"], [
    ["视频流", "预热总开，但帧错位：只省较早那帧的解码和编码", _ok.format("回答后取走帧") + "、不带历史：预热的 KV 能命中"],
    ["realtime", "每次渲染两遍提示（第一遍为截断算长度），无预热", _ok.format("只渲染一遍 + 预热")],
    ["RTX 5880 MoE 表", _no.format("没有"), _ok.format("有")],
    ["编码器位置", "在 Thinker 模型里", "不变（不能单独放卡）"],
    ["WebSocket 压缩", "开（默认）", "开（默认；关掉的效果见第 8 节）"],
]))
add('<div class="small">补丁开关不打开 = 上游行为。试过未采用：FlashInfer 的融合 allreduce（不支持 sm_89；其 PCIe IPC 实现可用，第四轮采用）、对称内存 one-shot allreduce（CUDA 图里未生效）。补丁与开关见附录。</div>')

# ================================================================== 四 结果与原因
add('<div id="p4"></div>' + part("四", "结果与原因"))
add(h2("s7", "7. 单路结果"))
cats = ["视频流\n不预热", "视频流\n预热", "realtime\n不预热", "realtime\n预热", "聊天接口"]
modes = ["vws", "vws+W", "rt", "rt+W", "chat-sys"]
ser = [("M* 原生", MS_PALE, [None, None, None, None, u(MSN, "chat-sys")]),
       ("M* 最终·2 卡", "#134e4a", [u(M2, m) for m in modes]),
       ("M* 最终·3 卡", MS, [u(MSF, m) for m in modes]),
       ("vLLM-Omni 原生", VO_PALE, [None, u(VON, "vws"), u(VON, "rt"), None, u(VON, "chat-sys")]),
       ("vLLM-Omni 最终", VO, [u(VOF, m) for m in modes])]
add(fig(grouped(cats, ser, width=1060, height=360, ylabel="稳态首 token 中位数（ms），很长指令"),
        "“–”= 该状态没有这个接口 / 做法。vLLM-Omni 原生视频流的预热总开，放在“预热”一格。M* 最终为第四轮代码（12-18 测）：2 卡与 vLLM-Omni 卡数对等，3 卡的编码器独占第 3 卡；vLLM-Omni 与 M* 原生为 12-17 测。",
        f"{SRC['single']}/*/records.jsonl（vLLM-Omni、M* 原生）、{SRC['handoff']}/*/records.jsonl（M* 最终）"))
_rows = []
for instr in INSTRS:
    for lab, m in [("视频流 不预热", "vws"), ("视频流 预热", "vws+W"), ("realtime 不预热", "rt"), ("realtime 预热", "rt+W"), ("聊天接口", "chat-sys")]:
        msn = cell(MSN, m, instr) if m == "chat-sys" else "–"
        von = cell(VON, {"vws+W": "vws"}.get(m, m), instr) if m in ("vws+W", "rt", "chat-sys") else "–"
        _rows.append([INSTR_LAB[instr] if lab.startswith("视频流 不") else "", lab, msn, cell(M2, m, instr, bold=True),
                      cell(MSF, m, instr), von,
                      cell(VOF, m, instr, bold=True), sgn(diff(u(M2, m, instr), u(VOF, m, instr))), sgn(diff(u(MSF, m, instr), u(VOF, m, instr)))])
add('<details><summary>三种指令长度的全部数字（点开）</summary>' + table(["指令", "接口 / 做法", "M* 原生", "M* 最终·2 卡", "M* 最终·3 卡", "vLLM-Omni 原生", "vLLM-Omni 最终", "M* 2 卡 − vLLM", "M* 3 卡 − vLLM"], _rows) + '</details>')
add(f'<p class="small">每格 2–3 个会话 × 20 次回答，去掉每会话第一次；两边最终版共 {nanswers(U, lambda k: k[0] in (MSF, M2, VOF))} 次回答，全部答对。'
    'M* 最终与 vLLM-Omni 不是同一天测的（12-18 对 12-17）；同日重测第三轮 3 卡最终版，与 12-17 的数相差 ≤ 4 ms（10.3）。</p>')
_sl2 = [(i, u(M2, "vws+W", i), u(MSF, "vws+W", i), u(VOF, "vws+W", i)) for i in ("short", "long")]
add('<div class="grid">'
    f'<div class="card"><h4>同一接口上两边谁快（很长指令）</h4><ul><li>视频流 + 预热：M* 2 卡 {u(M2, "vws+W")}、3 卡 {X[(MSF, "vws+W")]}，vLLM-Omni {X[(VOF, "vws+W")]} ms，M* 略快或持平。</li>'
    f'<li>realtime + 预热：M* 2 卡 {u(M2, "rt+W")}、3 卡 {X[(MSF, "rt+W")]}，vLLM-Omni {X[(VOF, "rt+W")]} ms，M* 快（原因在 vLLM-Omni 的 realtime 前端，第 8 节）。</li>'
    f'<li>聊天：M* 2 卡 {u(M2, "chat-sys")}、3 卡 {X[(MSF, "chat-sys")]}，vLLM-Omni {X[(VOF, "chat-sys")]} ms。</li>'
    f'<li>单路 2 卡与 3 卡差 ≤ 5 ms：编码器独占一卡对单路没有帮助，收益在多路（12.3、12.6）。</li>'
    f'<li>预热两边都省约 40 ms，正好一帧（第 9 节）。</li></ul></div>'
    + (f'<div class="card"><h4>视频流 + 预热：短、长指令下 M* 仍慢，以及原因</h4><ul>'
       f'<li>短 / 长指令（M* 2 卡）{_sl2[0][1]} / {_sl2[1][1]}，（M* 3 卡）{_sl2[0][2]} / {_sl2[1][2]}，vLLM-Omni {_sl2[0][3]} / {_sl2[1][3]} ms；2 卡对 2 卡慢 {_sl2[0][1] - _sl2[0][3]} / {_sl2[1][1] - _sl2[1][3]} ms。</li>'
       '<li>原因（短指令 nsys，10.3）：vLLM-Omni 每次回答都重新渲染指令，指令长时前端 51 ms、指令短时降到 37 ms，M* 前端约 36 ms 不随指令变，所以很长指令下 M* 前端的优势在短指令下消失；剩下的差距是编码器 → Thinker 的交接（GPU 空闲 12–15 ms）和 allreduce。</li>'
       '<li>可缩小：交接三项引擎改动估计约 10 ms（12.4）；视频会话改为一个长请求，推算 5–10 ms（12.5）。两项都未实现。</li></ul></div>' if all(a and b and c for _, a, b, c in _sl2) else "")
    + '</div>')

# ---------------------------------------------------------------- 8. 视频流 vs realtime
add(h2("s8", "8. vLLM-Omni 视频流与 realtime 的耗时差异"))
if IW and IR:
    add(qa(f"<b>同一 vLLM-Omni：视频流 + 预热 {X[(VOF, 'vws+W')]} ms，realtime + 预热 {X[(VOF, 'rt+W')]} ms，差 {_vgap} ms，差异全部在进入引擎之前</b>",
           f"两者预热后每次都只新算约 {r0(IW['new'])} token、较早那帧都命中编码器缓存，引擎里“调度 → 首 token”同为约 {r0(IW['sched->first'])} ms。"
           f"<b>差别全在进引擎之前</b>：realtime 的提问要排在最后那帧的处理之后（每帧回送两份整图 + 压缩），而且图到回答时才解码、处理。"))
    add(fig(FI.vws_rt_svg([("视频流 + 预热", IW), ("realtime + 预热", IR), ("视频流 不预热", IF.get("vws")), ("realtime 不预热", IF.get("rt"))]),
            f"在 vLLM-Omni 会话层加时间戳（临时，测完已还原），每格 2 个会话、{IW['n']} 次回答的中位数，和客户端首 token、引擎 prefix_lookup 时刻对齐。计时这一轮里视频流 + 预热为 {r0(IW['ttft'])} ms（比正式数据慢 {r0(IW['ttft'] - X[(VOF, 'vws+W')])} ms，主要是“渲染提示”一段波动：两轮分别 {r0(IW['ready->built'])} / {r0(IFN['vws+W']['ready->built'])} ms），realtime 与正式数据持平，所以这里两者只差 {r0(IR['ttft'] - IW['ttft'])} ms。",
            "results/g6-vo-iface/5880/vo-final（diag.log、server/shim.log、records.jsonl；scripts/probes/g6_vo_iface.py；临时计时代码 diag-full.diff）"))
    _seg = [("触发送到会话层", "send->recv", "realtime：最后那帧的 conversation.item.create 要先处理完——把整张图（约 100 KB）作为 conversation.item.added 和 .done 回送两遍，WebSocket 默认压缩（单独测压缩一份约 3.7 ms，scripts/probes/g6_vo_rt_item_bench.py）；提问在它后面才被读到。视频流的帧消息只回一条几十字节的 ack，且有单独的接收任务。"),
            ("等预热取消 / 等帧解码", None, "视频流要等较新那帧在线程里解完（realtime 不在这里解码，挪到了后面）。"),
            ("渲染提示（+ 处理图）", "ready->built", "视频流的图已是 PIL；realtime 渲染整段会话，图还是 base64 data URL。"),
            ("交给引擎前", "built->gen", "realtime 要先发 response.created、起回答任务、准备采样参数；这 8 ms 具体落在哪一步没有再细拆。"),
            ("引擎前处理 → 进调度", "gen->sched", "推断：realtime 的图到这里才解码、过 HF 图像处理器。"),
            ("调度 → 首 token", "sched->first", "相同：同样的新 token、同样的编码器缓存命中。")]
    _rws = []
    for lab, k, why in _seg:
        a = IW["recv->cancel"] + IW["cancel->ready"] if k is None else IW[k]
        b = IR["recv->cancel"] + IR["cancel->ready"] if k is None else IR[k]
        if k == "send->recv":
            a, b = IW["send->recv"], IR["send->recv"]
        _rws.append([lab, f"{a:.1f}", f"{b:.1f}", f"<b>{b - a:+.1f}</b>", why])
    _rws.append(["<b>首 token</b>", f"<b>{IW['ttft']:.0f}</b>", f"<b>{IR['ttft']:.0f}</b>", f"<b>{IR['ttft'] - IW['ttft']:+.0f}</b>", ""])
    add(table(["一次回答的一段（ms，预热）", "视频流", "realtime", "差", "原因（代码见 3.2、3.3）"], _rws))
    if IFN.get("vws+W") and IFN.get("rt+W"):
        _n1, _n2 = IFN["vws+W"], IFN["rt+W"]
        _it = IFR.get("items:rt+W", {})
        add(fig(S.hbars([("视频流 + 预热 · 压缩开（默认）", round(IW["ttft"]), VO_PALE), ("视频流 + 预热 · 压缩关", round(_n1["ttft"]), VO),
                         ("realtime + 预热 · 压缩开（默认）", round(IR["ttft"]), VO_PALE), ("realtime + 预热 · 压缩关", round(_n2["ttft"]), VO)],
                        width=900, label_w=300, vmax=180),
                f"验证：服务端加 --disable-websocket-compression 再测。realtime 的“触发送到会话层”从 {IR['send->recv']:.0f} 降到 {_n2['send->recv']:.0f} ms，视频流从 {IW['send->recv']:.0f} 降到 {_n1['send->recv']:.0f} ms；"
                f"realtime 仍比视频流慢 {_n2['ttft'] - _n1['ttft']:.0f} ms——压缩只是一部分，回答时才渲染、处理图的那部分还在。",
                "results/g6-vo-iface-nodeflate/5880/vo-final"))
        if _it:
            add(fig(S.hbars([("最后那帧的消息到达（相对提问发出）", max(0.0, _it["item_rx_after_send"]), "#c4cad4"),
                             ("回送 item.added + item.done（两份整图）", _it["echo"], "#b42318"),
                             ("启动预热任务", _it["warm_start"], "#d9a441"),
                             ("之后才读到 response.create", _it["end->resp_rx"], "#8a94a6"),
                             ("合计：提问发出 → 会话层读到", _it["send->resp_rx"], INK)], width=900, label_w=330, vmax=max(25, _it["send->resp_rx"] * 1.2)),
                    "realtime + 预热（压缩开）：会话层逐条处理消息，最后那帧的 conversation.item.create 处理完，才轮到紧跟着的 response.create。",
                    "results/g6-vo-iface-rtitem/5880/vo-final（rt.rx / rt.item.* 时间戳）"))
    add('<div class="grid"><div class="card"><h4>M* 两个接口耗时相同</h4><p>'
        f'M* realtime 回送的条目只带 id、不带图（3.4 的代码），图在独立的 data worker 进程里处理，所以 M* realtime + 预热 {X[(MSF, "rt+W")]} ms、视频流 + 预热 {X[(MSF, "vws+W")]} ms，几乎一样。</p></div>'
        '<div class="card"><h4>realtime 为何回送整张图</h4><ul>'
        '<li>conversation.item.added / done 是 OpenAI Realtime 协议规定的确认事件：告诉客户端条目已进入会话、排在哪条之后（previous_item_id）、最终 id。用于客户端同步会话状态；模型的回答、语音转写也通过同样的事件出现。</li>'
        f'<li>协议只要求回送条目，没有要求带原始图片。vLLM-Omni 把条目整体序列化回送（{loc(f"{VO_SRC}/realtime/connection.py", "async def _send_conversation_item_added_and_done")}），图像条目因此带上整张 base64 图，每帧两份。</li>'
        f'<li>同一文件对语音已做了省略：“Do not echo the client\'s potentially large audio payload”（{loc(f"{VO_SRC}/realtime/connection.py", "Do not echo the client")}）；图像没有同样处理。</li>'
        '<li>本测试客户端不使用这些回送，只读回答文字、结束和错误事件（bench/instr_once.py）。</li></ul></div>'
        '<div class="card"><h4>vLLM-Omni realtime 能怎么改</h4><ul><li>回送条目时不带图片数据（OpenAI 协议允许只回 id）；</li><li>或关闭 WebSocket 压缩（一个启动参数）；</li>'
        '<li>像视频流一样，图像条目到达时就在线程里解码。</li></ul><p class="small">三项都只在会话层，未实现。</p></div></div>')
else:
    add('<div class="warn">待测</div>')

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
    '<div class="card"><h4>能否再降</h4><ul><li>同一次前向里多算 token 几乎不增加这 30 ms：多路请求合批时这笔是分摊的（12.6）。</li>'
    '<li>单路要降只能减少搬运量：更低精度的权重（FP8 约减半，未测，需评估精度），或更多卡分摊（TP4）。</li></ul></div></div>')
if all(_fx[v][0] is not None for v in (MSF, VOF)):
    add(fig(F.ttft_model_svg([("M* 最终 · 预热（现算 1 帧）", _fx[MSF][1], _fx[MSF][0], 1), ("M* 最终 · 不预热（现算 2 帧）", _fx[MSF][1], _fx[MSF][0], 2),
                              ("vLLM-Omni 最终 · 预热", _fx[VOF][1], _fx[VOF][0], 1), ("vLLM-Omni 最终 · 不预热", _fx[VOF][1], _fx[VOF][0], 2)]),
            "“每帧”= 不预热 − 预热；“固定”= 预热 − 每帧。", "第 7 节视频流、很长指令的稳态中位数"))
_cs = F.composition_svg([("M* 最终（第三轮）· 预热", F_MS_W), ("M* 最终（第三轮）· 不预热", F_MS_N), ("vLLM-Omni 最终 · 预热", F_VO_W), ("vLLM-Omni 最终 · 不预热", F_VO_N)])
if _cs:
    add(fig(_cs, "nsys 逐段（很长指令、视频流，各 9 次回答的中位数）。预热省下的：视觉编码少一帧、Thinker 少一半 token；MoE 几乎不变。", f"{SRC['nsys_final']}/"))
_floor = 3 * 2048 * 768 * 128 * 48 * 2 / 2 / 960e9 * 1000
_mf = [(lab, p["thk_moe"], c) for lab, p, c in (("M* 预热（约 300 token）", F_MS_W, MS), ("M* 不预热（约 600 token）", F_MS_N, MS_PALE),
                                                ("vLLM-Omni 预热", F_VO_W, VO), ("vLLM-Omni 不预热", F_VO_N, VO_PALE)) if p]
if _mf:
    add(fig(F.moe_floor_svg(_mf, _floor),
            f"48 层 × 128 专家 × 3 个 2048×768 矩阵 ≈ 290 亿参数 = 58 GB（bf16），TP2 每卡 29 GB；几百个 token 时所有专家都会被用到，权重要整个读一遍；"
            f"RTX 5880 显存带宽 960 GB/s → 约 {_floor:.0f} ms。token 翻倍只多几毫秒：这块是带宽下限，两边一样。", "模型 config.json；nsys 的 fused_moe 核时间"))

# ---------------------------------------------------------------- 10. nsys
add(h2("s10", "10. GPU 时间线与 M* 的优化（第三、四轮）"))
add('<div class="callout">本节前半（10.1–10.2）和第 9 节的 nsys 分段、第 12 节的 walk 计时，采自<b>第三轮最终版</b>（3 卡、NCCL allreduce），所以图中 M* 的稳态数比第 1、7 节（第四轮代码）高几毫秒；第四轮的改动和效果见 10.3。</div>')
_tl = []
for lab, p, note in [("M* 上游档位、编码器同卡 · 预热", F_POW2_W, "3 卡"), ("M* 最终（第三轮）· 预热", F_MS_W, "3 卡"), ("vLLM-Omni 最终 · 预热", F_VO_W, "2 卡"),
                     ("M* 最终（第三轮）· 不预热", F_MS_N, "3 卡"), ("vLLM-Omni 最终 · 不预热", F_VO_N, "2 卡")]:
    if p:
        a = p["front"]; b = a + p["enc"]; c = b + p["gap"]
        _tl.append((lab, [("front", 0, a), ("enc", a, b), ("gap", b, c), ("thk", c, c + p["thk"])], note))
if _tl:
    add(fig(F.timeline_svg(_tl, title="从提问到首 token：GPU 在哪段时间算什么"),
            "nsys 2026.6.1 采集每个核函数（含 CUDA 图内部），按客户端提问时刻对齐。黄色段 GPU 空闲：M* 两个节点之间的交接；vLLM-Omni 没有这段。"
            "两次采集之间黄色段在 12–17 ms 之间变，Thinker 段跟着反向变（allreduce 里有一张卡在等另一张），所以稳定的比较是“编码完 → 首 token”整段。",
            f"{SRC['nsys_final']}/、{SRC['nsys']}/；scripts/probes/nsys_turns.py、nsys_phases.py"))


def _phrow(lab, p):
    if not p:
        return [lab] + ["待测"] * 7
    return [lab, f"{p['front']:.0f}", f"{p['enc']:.0f}", f"{p['gap']:.1f}", f"{p['thk']:.0f}", f"{p['thk_moe']:.0f}", f"{p['thk_allreduce']:.0f}", f"<b>{p['ttft']:.0f}</b>"]


add('<details><summary>逐段数字（点开）</summary>' + table(["很长指令（ms）", "提问→GPU", "视觉编码", "交接", "Thinker", "其中 MoE", "其中 allreduce", "首 token"], [
    _phrow("M* 上游档位 · 预热", F_POW2_W), _phrow("M* 最终（第三轮）· 预热", F_MS_W), _phrow("vLLM-Omni 最终 · 预热", F_VO_W),
    _phrow("M* 上游档位 · 不预热", F_POW2_N), _phrow("M* 最终（第三轮）· 不预热", F_MS_N), _phrow("vLLM-Omni 最终 · 不预热", F_VO_N)]) + '</details>')
if F_MS_W and F_VO_W:
    add('<div class="grid">'
        f'<div class="card"><h4>M* 快在前端</h4><p>提问 → GPU 开始：M* {F_MS_W["front"]:.0f}，vLLM-Omni {F_VO_W["front"]:.0f} ms（预热）。Rust 前端 + 独立 data worker；vLLM-Omni 在 API 进程里跑渲染和 HF 处理器。</p></div>'
        f'<div class="card"><h4>M* 慢在交接</h4><p>编码完 → 首 token：M* {F_MS_W["gap"] + F_MS_W["thk"]:.0f}，vLLM-Omni {F_VO_W["gap"] + F_VO_W["thk"]:.0f} ms。编码器和 Thinker 是两个节点，中间要登记输出、跨进程拷贝、调度、plan（第 12.4 节）。</p></div></div>')
if F_POW2_W and F_MS_W:
    _sg = lambda p: [round(p["front"]), round(p["enc"]), round(p["gap"] + p["thk"]), round(p["ttft"])]
    add(fig(grouped(["提问 → GPU 开始", "视觉编码", "编码完 → 首 token", "首 token"], [("上游档位 + 编码器同卡", MS_PALE, _sg(F_POW2_W)), ("最终版", MS, _sg(F_MS_W))],
                    width=900, height=300, ylabel="nsys 中位数（ms），预热、很长指令"),
            "本轮 M* 的配置优化各省多少：档位贴步长、编码器挪卡后，编码 1200 patch 不再补到 2048，Thinker 312 token 不再补到 512；前端少了指令分词。",
            f"{SRC['nsys']}/ms-pow2、{SRC['nsys_final']}/ms-final"))
_ab = {k: u(k, "vws+W", D=AB) for k in ("M* 最终", "M* 最终(NCCL)", "M* 最终(同步存编码)", "vLLM-Omni 最终")}
_abr = [(lab, v, c) for lab, v, c in (("NCCL allreduce + 异步存编码（= 最终版配置）", _ab["M* 最终(NCCL)"], MS), ("one-shot allreduce + 异步存编码", _ab["M* 最终"], MS_PALE),
                                      ("one-shot allreduce + 同步存编码", _ab["M* 最终(同步存编码)"], MS_PALE), ("vLLM-Omni 最终", _ab["vLLM-Omni 最终"], VO)) if v]
if _abr:
    add('<details><summary>两项没有效果的小改动（点开）</summary>' + fig(S.hbars(_abr, width=900, label_w=340, vmax=160),
        "端到端都在服务实例间波动（约 ±5 ms）以内；one-shot allreduce 在 CUDA 图里没生效，最终版不用。", f"{SRC['ab']}（同一天，分词缓存之前；视频流 + 预热，很长指令）") + '</details>')

# ---------------------------------------------------------------- 10.3 第四轮
R4 = [("M* 最终", "M* 最终（同日重测）", S.PALE_MS), ("M* 最终+PCIe allreduce", "+ PCIe allreduce", "#7fb8b1"),
      ("M* 最终+PCIe allreduce+主机算位置", "+ 主机算位置", MS),
      ("M* 卡数对等版（编码器同卡+PCIe allreduce+主机算位置）", "卡数对等版（2 卡计算）", "#134e4a")]
R4 = [(k, lab, c) for k, lab, c in R4 if any(HO.get((k, "vws+W", i)) for i in INSTRS)]
r4 = lambda k, m, i: (HO.get((k, m, i)) or {}).get("steady")
if R4:
    add("<h3>10.3 第四轮：allreduce 与交接（2026-12-18）</h3>")
    _v0, _v2 = "M* 最终", "M* 最终+PCIe allreduce+主机算位置"
    _d = [diff(r4(_v2, "vws+W", i), r4(_v0, "vws+W", i)) for i in INSTRS]
    add('<div class="callout"><ul>'
        f'<li>两项改动合计，视频流 + 预热短 / 长 / 很长指令 <b>{" / ".join(sgn(x) for x in _d)} ms</b>，其余接口同向；每格 3 个会话 × 19 次回答，全部答对。</li>'
        f'<li>很长指令下 M* {r4(_v2, "vws+W", "xlong")} ms，vLLM-Omni {u(VOF, "vws+W")} ms，持平；短、长指令还差 '
        f'{diff(r4(_v2, "vws+W", "short"), u(VOF, "vws+W", "short"))} / {diff(r4(_v2, "vws+W", "long"), u(VOF, "vws+W", "long"))} ms。</li>'
        '<li>同一组卡（0、1、6）依次跑，不与其他 M* 服务同时跑；第一组是同日重测的最终版，作基线。</li></ul></div>')
    add(fig(grouped([INSTR_LAB[i].replace("（", "\n（") for i in INSTRS],
                    [(lab, c, [r4(k, "vws+W", i) for i in INSTRS]) for k, lab, c in R4] + [("vLLM-Omni 最终", VO, [u(VOF, "vws+W", i) for i in INSTRS])],
                    width=1060, height=340, ylabel="视频流 + 预热，稳态首 token 中位数（ms）"),
            "M* 依次叠加改动（同日、同卡）。vLLM-Omni 为第 7 节的正式数据（12-17）。卡数对等版：编码器与 Thinker rank 0 同卡，只在 2 张卡上计算。",
            f"{SRC['handoff']}/*/records.jsonl；{SRC['single']}/vo-final/records.jsonl"))
    _modes = [("视频流 + 预热", "vws+W"), ("realtime + 预热", "rt+W"), ("视频流 不预热", "vws"), ("聊天接口", "chat-sys")]
    _rows = []
    for i in INSTRS:
        for lab, m in _modes:
            _rows.append([INSTR_LAB[i] if m == "vws+W" else "", lab] + [r4(k, m, i) if r4(k, m, i) is not None else "—" for k, _, _ in R4]
                         + [u(VOF, m, i) if u(VOF, m, i) is not None else "—"])
    add('<details><summary>全部接口的数字（点开）</summary>' + table(["指令", "接口", *[lab for _, lab, _ in R4], "vLLM-Omni 最终"], _rows) + '</details>')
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
    add('<div class="grid"><div class="card"><h4>卡数对等：编码器与 Thinker 同卡（只用 2 张卡计算）</h4><ul>'
        f'<li>最终版配置只把编码器挪回 rank 0：视频流 + 预热短 / 长 / 很长 {u(_e0, "vws+W", "short")} / {u(_e0, "vws+W", "long")} / {u(_e0, "vws+W")} ms，'
        f'同日 3 卡最终版 {r4(_v0, "vws+W", "short")} / {r4(_v0, "vws+W", "long")} / {r4(_v0, "vws+W", "xlong")} ms。短、长指令反而更快。</li>'
        + (f'<li>再加 A1、A2：{r4(_e, "vws+W", "short")} / {r4(_e, "vws+W", "long")} / {r4(_e, "vws+W", "xlong")} ms；vLLM-Omni（2 卡）{u(VOF, "vws+W", "short")} / {u(VOF, "vws+W", "long")} / {u(VOF, "vws+W")} ms。</li>' if r4(_e, "vws+W", "short") else "")
        + '<li>推断（未单独验证）：编码器和 Thinker rank 0 在同一进程，编码输出不用经共享内存交给 rank 0；代价是 rank 0 显存紧，部分 CUDA 图档位捕获不下（只挪编码器：Thinker 102 档中 22 档，都是 1024 token 或 batch 32；再加 A1、A2：视觉编码 8 档中 2 档），单路预热用的档都能捕获；3 路时同卡更慢（12.6：视频流 + 预热 176 对 135 ms）。</li></ul>'
        f'<p class="small">来源：{SRC["single"]}/ms-final-enc0、{SRC["handoff"]}/ms-final-enc0-a1a2；配置 configs/g6final/mstar_final_enc0.yaml、mstar_final_enc0_pcie.yaml；捕获失败见各自 server.log</p></div>'
        '<div class="card"><h4>还差在哪（短指令）</h4><ul>'
        '<li>短指令时 vLLM-Omni 每次渲染的指令短，前端只要约 37 ms，和 M* 的 36 ms 持平；M* 很长指令下前端快 16 ms 的优势没有了（nsys，results/g6-nsys-short）。</li>'
        '<li>剩下的是编码器 → Thinker 交接：GPU 空闲 12–15 ms，其中编码器收尾 3 ms、Thinker 收消息和调度约 5 ms、admit / plan 3 ms、preprocess 1 ms（nsys 一次典型回答，scripts/probes/nsys_window.py）。A2 只省了准备输入那一段的一部分。</li>'
        '<li>下一步：交接期间 Thinker 先做与图无关的调度和 plan；编码输出 GPU 直传。</li></ul></div></div>')

# ================================================================== 五 图形式
add('<div id="p5"></div>' + part("五", "图形式", "M* 把模型写成图：分区、节点、walk；这在 G6 里有什么用、代价是什么"))
add(h2("s11", "11. G6 的收益来源与 M* 的 walk 结构"))
add(qa("<b>收益全部来自缓存复用；M* 中不存在可单独跳过的文本 walk</b>",
       "<b>是，只是 KV 复用。</b>能省的两边都省了：指令 0 计算（前缀缓存）、语音部分不跑（只出文字）、较早那帧不重算（编码缓存 + 预热）。"
       "M* 里<b>没有一个可以跳过的“文本 walk”</b>：指令和帧在同一个 prefill_vision 步里，命中的部分在 Thinker 节点内被切掉。把指令拆成单独一步再整步跳过，第一轮试过，能跳，但每多一步约 17 ms 的固定开销让它更慢。剩下的是新帧，任何形式都省不掉。"))
add(fig(FI.walk_graph_svg(), "M* 把 Qwen3-Omni 写成 3 个分区、9 种 walk。一次 G6 回答只排 2 种：1 步 prefill_vision（视觉编码 → Thinker prefill）+ 几步 thinker_text_decode。",
        f"{loc(f'{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py', 'def get_graph_walk_graphs')}、{loc(f'{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py', 'def walk_plan(')}"))
add(fig(FI.prompt_compute_svg(3456, 312, 3768 - int(IW.get("new", 312))), "同一份提示（很长指令、预热后）在三种做法里怎么变成计算。斜线 = 命中、不算；色块 = 本步要算的 token。",
        f"{loc(f'{MS_SRC}/mstar/engine/engine.py', 'def _skip_cached_prefix(')}（整段命中则返回 None，跳过前向）；拆步结果见 docs/v1/DESIGN.md"))
add(excerpt(f"{MS_SRC}/mstar/model/qwen3_omni/qwen3_omni_model.py", "def _thinker_steps(", 24, title="提示怎么切成步"))
add(excerpt(f"{MS_SRC}/mstar/engine/engine.py", "def _skip_cached_prefix(", 30, hl=("return None",), title="命中部分在节点内切掉"))
_lab_s = (u(MSF, "vws+W", "short"), u(MSF, "vws+W"), u(VOF, "vws+W", "short"), u(VOF, "vws+W"))
add(table(["这一部分", "vLLM-Omni", "M*", "本场景结果"], [
    ["语音部分（Talker / Code2Wav）", "只部署 Thinker", "walk_plan 不排（只出文字）", "两边都不跑"],
    ["指令的 prefill 计算", "前缀缓存：调度只排未命中 token", "前缀缓存：Thinker 节点切掉命中部分", "两边都 0"],
    ["指令单独成一个 walk 再跳过", "无此概念", "本来就没有；拆出来能整步跳过", "更慢：每步固定开销约 17 ms"],
    ["新 token 读指令的 KV（注意力）", "必须", "必须", f"不可跳：答案依赖指令。代价很小：短 / 很长指令 M* {_lab_s[0]} / {_lab_s[1]}，vLLM-Omni {_lab_s[2]} / {_lab_s[3]} ms"],
    ["已预热帧的视觉编码", "编码器缓存命中", "编码缓存命中", "两边都省"],
    ["已预热帧的 KV", "原生对不上；最终版命中", "命中", "两边最终版都省"],
    ["新到的帧（编码 + prefill）", "必须", "必须", "下限"],
]))

add(h2("s12", "12. 图形式的价值，以及每次回答的固定开销"))
add('<div class="callout"><ul><li>能“跳”的已经都跳了；剩下一条关键路径：<b>新帧 → 预处理 → 视觉编码 → Thinker prefill → 首 token</b>，这条路上没有可跳的 walk。</li>'
    '<li>M* 多出来的固定开销不是“图”这个抽象本身，而是能改的几件事：CUDA 图档位补齐（改配置，本轮已改）、两个节点之间的交接（改引擎，未做）。</li>'
    '<li>图形式真正的价值在<b>放置、档位都是配置</b>：编码器挪到第 3 卡，单路几乎无效，3 路时明显赢（12.6）。vLLM-Omni 要做到同样的放置需要另配编码器实例和传输（12.3）。</li></ul></div>')
add("<h3>12.1 一次回答的关键路径与各段优化空间</h3>")
_w = _wk("vws+W:xlong")
_wt, _wa, _wf = _w.get("timeline_ms", {}), _w.get("walk_all_ms", {}), _w.get("walk_fwd_ms", {})
if _wt and F_VO_W and IW:
    _between = _wt["conductor ingest → first chunk"] - _wa["vision_encoder/prefill_vision"] - _wa["Thinker/prefill_vision"]
    add(table(["段（很长指令，预热后，新算 1 帧）", "M* 最终", "vLLM-Omni 最终", "可否省去", "优化方式"], [
        ["收消息、解码、预处理、渲染提示", f"{_wt['recv → preprocess done']:.0f}", f"{IW['send->recv'] + IW['recv->cancel'] + IW['cancel->ready'] + IW['ready->built'] + IW['built->gen'] + IW['gen->sched']:.0f}（到进调度）", "不能：新帧必须现处理", "较早那帧已在预热时做完"],
        ["视觉编码（新帧）", f"{_wa['vision_encoder/prefill_vision']:.0f}（前向 {_wf['vision_encoder/prefill_vision']:.0f}）", f"{F_VO_W['enc']:.0f}（nsys）", "不能", "档位贴步长（12.2，已做）"],
        ["编码 → Thinker 交接、walk 进出", f"{_between:.0f}", f"{F_VO_W['gap']:.1f}（nsys）", "部分能", "交接三项改动（12.4）"],
        ["Thinker prefill（约 300 token）", f"{_wa['Thinker/prefill_vision']:.0f}（前向 {_wf['Thinker/prefill_vision']:.0f}）", f"{F_VO_W['thk']:.0f}（nsys）", "不能", "MoE 已在带宽下限附近（第 9 节）"],
        ["指令、语音部分、较早那帧", "0", "0", "已经跳过", "前缀缓存 / 只出文字 / 预热"],
    ]))
    add(f'<p class="small">M*：{SRC["single"]}/ms-final 的 --log-stats 请求时间线（{_w.get("n")} 次回答中位数，walks.json）；“交接”= conductor 收到 → 第一个输出块，减去两个 walk 各自的时间。vLLM-Omni：第 8 节计时与 nsys。</p>')
add("<h3>12.2 固定开销 ①：CUDA 图档位补齐（以及每步预算）</h3>")
if all(SC.values()):
    _cats = [("text", 60), ("text", 150), ("text", 300), ("text", 600), ("image", 1), ("image", 2)]
    _cl = []
    for k in _cats:
        t = SC["mstar-final"].get(k, (None, None))[1]
        _cl.append((f"文本\n约 {t} token" if k[0] == "text" else f"图 {k[1]} 张\n约 {t} token"))
    add(fig(FI.step_cost_svg(_cl, [("M* 原生", MS_PALE, [SC["mstar-native"].get(k, (None,))[0] for k in _cats]),
                                   ("M* 最终", MS, [SC["mstar-final"].get(k, (None,))[0] for k in _cats]),
                                   ("vLLM-Omni 原生", VO_PALE, [SC["vllm-omni-default"].get(k, (None,))[0] for k in _cats]),
                                   ("vLLM-Omni 最终", VO, [SC["vllm-omni-tuned"].get(k, (None,))[0] for k in _cats])]),
            "一次不带缓存的 prefill（max_tokens 1）的首 token，每格 20 次中位数。M* 3 卡、vLLM-Omni 2 卡。",
            f"results/g6-final-stepcost/{M}/*.jsonl（scripts/run_g6_step_cost_buckets_cuda.sh、run_g6_step_cost_vllm_tuned_cuda.sh）"))
    add('<div class="grid"><div class="card"><h4>读法</h4><ul>'
        f'<li><b>档位补齐</b>：M* 把 Thinker prefill 和视觉编码都捕获成 CUDA 图，按档位回放；原生档位是 2 的幂，1 张图约 1200 patch 补到 2048、约 300 token 补到 512。最终版在步长附近加档：1 张图 {SC["mstar-native"][("image", 1)][0]} → {SC["mstar-final"][("image", 1)][0]} ms。</li>'
        f'<li><b>每张图一对 walk</b>：原生 2 张图比 1 张多 {SC["mstar-native"][("image", 2)][0] - SC["mstar-native"][("image", 1)][0]} ms；最终版把相邻的图并成一组，只多 {SC["mstar-final"][("image", 2)][0] - SC["mstar-final"][("image", 1)][0]} ms（vLLM-Omni 多 {SC["vllm-omni-tuned"][("image", 2)][0] - SC["vllm-omni-tuned"][("image", 1)][0]} ms）。在 M* 里 walk 越少越快。</li>'
        f'<li><b>每步预算</b>：M* 每步最多 1024 token，约 2600 token 的提示分 3 步：{SC["mstar-final"][("text", 600)][0]} ms；vLLM-Omni 一步算完：{SC["vllm-omni-tuned"][("text", 600)][0]} ms。G6 预热后每次只新算约 300 token，碰不到这个上限；换指令（不预热）时碰得到（第 13 节）。</li>'
        '</ul></div><div class="card"><h4>这是图形式的长处</h4><ul>'
        '<li>档位在 M* 里是配置（prefill_token_buckets），可以按节点、按 walk 分别给；vLLM-Omni 的 prefill 不捕获，没有这个旋钮，也没有这笔补齐的账。</li>'
        '<li>档位不能无限加：每档占显存。编码器和 Thinker 同卡时 rank 0 捕获不全（第二轮加太多档全部掉回不捕获；现在的档位只有 Thinker 的 22 / 102 档和视觉编码的 2 / 8 档回落，单路用到的档都在）；编码器挪到第 3 卡后全部装下。</li>'
        f'<li>M* 原生没有 5880 的 MoE 表，所以“原生”一列同时包含档位和 MoE 表两项；vLLM-Omni 加不加表单步只差 0–3 ms。</li></ul></div></div>')
    _sct = [[(f"文本 {SC['mstar-final'][k][1]} token" if k[0] == "text" else f"图 {k[1]} 张"), SC["mstar-native"].get(k, ("—",))[0], SC["mstar-final"].get(k, ("—",))[0],
             SC["vllm-omni-default"].get(k, ("—",))[0], SC["vllm-omni-tuned"].get(k, ("—",))[0]] for k in _cats]
    add('<details><summary>数字（点开）</summary>' + table(["一次 prefill（ms）", "M* 原生", "M* 最终", "vLLM-Omni 原生", "vLLM-Omni 最终"], _sct) + '</details>')
add("<h3>12.3 固定开销 ②：编码器放在哪张卡</h3>")
add('<div class="grid"><div class="card"><h4>单路：挪卡没有收益，同卡反而略快</h4><p>单路是一条串行的链：新帧 → 编码 → prefill → 首 token。编码放到别的卡，这条链不会变短，还要多一次跨进程传输。'
    f'第四轮代码下 2 卡（同卡）对 3 卡：很长指令视频流 + 预热 {u(M2, "vws+W")} / {u(MSF, "vws+W")} ms，短指令 {u(M2, "vws+W", "short")} / {u(MSF, "vws+W", "short")} ms。'
    '同卡时 rank 0 少捕获几档 CUDA 图（Thinker 102 档中 22 档，视觉编码 8 档中 2 档），但单路预热用到的档都捕获得下（10.3）；3 路时同卡更慢（12.6），原因推断为编码与 Thinker 排在同一张卡上、不能并行；档位少捕获的影响没有单独验证。</p></div>'
    '<div class="card"><h4>多路：挪卡明显赢</h4>'
    + (f'<p>3 路同时跑，同一份最终版（第四轮代码）只改编码器位置：视频流 + 预热 {MUL[(M2, "vws+W")]} → {MUL[(MSF, "vws+W")]} ms，聊天 {MUL[(M2, "chat-sys")]} → {MUL[(MSF, "chat-sys")]} ms（12.6）。</p>' if MUL[(MSF, "vws+W")] else "")
    + '<p class="small">vLLM-Omni 本轮部署里，视觉编码器在 Thinker 的模型里，和 Thinker 同卡、同一个前向。vLLM 0.34 另有把编码器拆成单独实例、经连接器传编码输出的实验功能（ec_transfer_config），vLLM-Omni 也能按阶段分卡（Thinker / Talker / Code2Wav）；Qwen3-Omni 的编码器单独放卡在 vLLM-Omni 里没有现成部署，本研究未测。M* 的区别是编码器本来就是一个节点，换卡只改配置里的 ranks。</p></div></div>')
add("<h3>12.4 固定开销 ③：walk 本身和两个 walk 之间</h3>")
_wn = _wk("vws:xlong")
if _w and _wn:
    def _wrow(v):
        t, a, f = v["timeline_ms"], v["walk_all_ms"], v["walk_fwd_ms"]
        enc, thk = a["vision_encoder/prefill_vision"], a["Thinker/prefill_vision"]
        return [f"{f['vision_encoder/prefill_vision']:.1f}", f"{enc - f['vision_encoder/prefill_vision']:.1f}", f"{f['Thinker/prefill_vision']:.1f}",
                f"{thk - f['Thinker/prefill_vision']:.1f}", f"{t['conductor ingest → first chunk'] - enc - thk:.1f}", f"<b>{t['conductor ingest → first chunk']:.1f}</b>"]
    _a, _b = _wrow(_wn), _wrow(_w)
    _labs = ["视觉编码 walk：前向", "视觉编码 walk：前向之外（准入、准备输入、回报）", "Thinker prefill walk：前向", "Thinker prefill walk：前向之外（TP2 两卡同步）",
             "两个 walk 之间与前后（派发、编码输出跨卡交给 Thinker、首 token 回传）", "合计：conductor 收到 → 第一个输出块"]
    add(table(["M* 最终（很长指令，ms）", "不预热（新算 2 帧）", "预热（新算 1 帧）"], [[l, x, y] for l, x, y in zip(_labs, _a, _b)]))
    add(fig(F.handoff_svg([("编码器收尾、登记输出", 2.0), ("Thinker 收消息", 2.0), ("rank 0 调度", 2.5), ("拷编码输出上 GPU（跨进程）", 6.0), ("plan、发射 CUDA 图", 5.0)], [2.0, 2.0, 2.5, 1.5, 0.5]),
            "“两个 walk 之间”这段里 CPU 在做什么（nsys NVTX 区间，最终版、预热，一次典型回答）。下：三项引擎改动后的估计，未实现。", "scripts/probes/nsys_window.py"))
    add(table(["引擎改动（估计，未实现）", "省多少"], [["只传新帧的编码输出（较早那帧 Thinker 已有缓存）", "2–3 ms"], ["plan 提前到编码期间做", "4–5 ms"], ["编码输出 GPU 直传（P2P 可用），不经共享内存", "3–4 ms"]]))
add("<h3>12.5 减少 walk 与请求次数的方案</h3>")
add(table(["想法", "现在的状态", "能省多少", "判断"], [
    ["只出文字时不跑 Talker / Code2Wav", "已经是（walk_plan 返回空）；vLLM-Omni 只部署 Thinker", "整个语音部分", "<span class='tag t-ok'>已做</span>"],
    ["指令 0 计算", "已经是：命中部分在 Thinker 节点内切掉，不单独成 walk", "3100 token 的 prefill", "<span class='tag t-ok'>已做</span>"],
    ["指令单独成一个 walk 再整步跳过", "第一轮试过：每多一步约 17 ms 固定开销", "负收益", "<span class='tag t-no'>不做</span>"],
    ["较早那帧提前编码 + prefill", "预热已经做了（KV 和编码都命中）", "一帧，约 40 ms", "<span class='tag t-ok'>已做</span>"],
    ["较新那帧提前算", "它和提问同时到，没有提前量", "—", "<span class='tag t-no'>做不到</span>"],
    ["相邻的图并成一组", "最终版已做（一对 walk）", "2 张图约 −125 ms（12.2）", "<span class='tag t-ok'>已做</span>"],
    ["编码与 Thinker prefill 放进同一个节点", "M* 是两个节点；vLLM-Omni 是同一个前向", "交接那段（12.4）", "<span class='tag t-mid'>可做</span> 代价是失去编码器单独放卡"],
    ["一个会话只开一个长请求，新帧作为输入追加", "M* 已有两种会话原语：全双工 realtime 用 live_result_stream 开 end_input: false 的长请求（目前只支持音频）；Cosmos3 用 SessionStore 在请求之间保留节点状态。Qwen3-Omni 视频会话都没接",
     "每次回答的重渲染、分词、请求进出、前缀查找；推算单路 5–10 ms", "<span class='tag t-mid'>值得做</span> 图形式独有；单路收益小于交接"],
]))
add(f'<p class="small">代码：长请求 {loc(f"{MS_SRC}/rust/server/src/realtime/conversation.rs", "async fn open(&mut self)")}（end_input: false、live_result_stream）；'
    f'客户端流 {loc(f"{MS_SRC}/mstar/streaming/topology.py", "class ClientAudio")}；会话状态 {loc(f"{MS_SRC}/mstar/model/cosmos3/sessions.py", "class SessionStore")}。</p>')
add("<h3>12.6 图形式的优势场景：多路摄像头</h3>")
_mc, _mm = ["视频流 + 预热", "realtime + 预热", "聊天接口"], ["vws+W", "rt+W", "chat-sys"]
add(fig(grouped(_mc, [("M* 最终·3 卡（编码器在第 3 卡）", MS, [MUL[(MSF, m)] for m in _mm]), ("M* 最终·2 卡（编码器与 Thinker 同卡）", "#134e4a", [MUL[(M2, m)] for m in _mm]),
                      ("vLLM-Omni 最终", VO, [MUL[(VOF, m)] for m in _mm])], width=960, height=330, ylabel="3 路同时：稳态首 token 中位数（ms），很长指令"),
        "3 个客户端同时连同一服务，每路都和单路相同；每格 3 轮 × 3 路 × 20 次回答，全部答对。M*、vLLM-Omni 均为 12-18 同日重测（M* 第四轮代码），vLLM-Omni 2 卡。", f"{SRC['multi']}/*/records-c*.jsonl"))
_mrow = [[lab, cell(M2, m, D=MU, bold=True), cell(MSF, m, D=MU, bold=True), cell(VOF, m, D=MU, bold=True),
          sgn(diff(MUL[(M2, m)], MUL[(VOF, m)])), sgn(diff(MUL[(MSF, m)], MUL[(VOF, m)])), sgn(diff(MUL[(MSF, m)], MUL[(M2, m)]))] for lab, m in zip(_mc, _mm)]
add(table(["3 路（ms）", "M* 最终·2 卡", "M* 最终·3 卡", "vLLM-Omni 最终（2 卡）", "M* 2 卡 − vLLM", "M* 3 卡 − vLLM", "挪卡的作用"], _mrow))
_vo0 = {m: (MU_VO0.get((VOF, m, "xlong")) or {}).get("steady") for m in _mm}
_r3 = lambda v, m: u(v + R3SUF, m, D=MU)
add(table(["3 路 · 前一次（第三轮代码，12-17 测，ms）", "M* 2 卡", "M* 3 卡", "vLLM-Omni 2 卡"],
          [[lab, _r3(M2, m), _r3(MSF, m), _vo0[m]] for lab, m in zip(_mc, _mm)]))
add('<div class="callout">'
    f'卡数对等（各 2 卡）：3 路 M* 每个接口都快，视频流 + 预热 {MUL[(M2, "vws+W")]} 对 {MUL[(VOF, "vws+W")]} ms，realtime {MUL[(M2, "rt+W")]} 对 {MUL[(VOF, "rt+W")]}，聊天 {MUL[(M2, "chat-sys")]} 对 {MUL[(VOF, "chat-sys")]}。'
    f'多给 M* 一张卡（编码器独占）再快：视频流 + 预热 {MUL[(M2, "vws+W")] - MUL[(MSF, "vws+W")]} ms、聊天 {MUL[(M2, "chat-sys")] - MUL[(MSF, "chat-sys")]} ms，realtime 只快 {MUL[(M2, "rt+W")] - MUL[(MSF, "rt+W")]} ms。'
    '同一项配置，单路几乎无效、3 路明显赢——这就是图形式的价值。推断的原因（未做核函数级验证）：一路在编码时，别的路的 Thinker 在另外两张卡上同时算。'
    '第 3 张卡是 M* 上游部署本来就占的（放语音部分）；vLLM-Omni 不能单独放编码器，多一张卡也用不上。'
    f'<br><b>噪声提示</b>：上表是前一次的数。vLLM-Omni 同一配置两天测出视频流 + 预热 {_vo0["vws+W"]} 与 {MUL[(VOF, "vws+W")]} ms，3 路对环境（主机负载）敏感；M* 前后两次的方向一致、名次不变，但单个差值不要读得太细。</div>')

# ================================================================== 六 其他
add('<div id="p6"></div>' + part("六", "其他"))
add(h2("s13", "13. 中途换指令"))
_sm = [("视频流\n预热", "vws+W"), ("视频流\n不预热", "vws"), ("realtime\n预热", "rt+W"), ("realtime\n不预热", "rt"), ("聊天", "chat-sys")]


def _swv(v, m, k):
    r = swr(v, m, "xlong")
    return r["ttft"].get(k) if r else None


if SW:
    add(fig(grouped([a for a, _ in _sm], [("M* 平时", MS_PALE, [_swv(MSF, m, "steady") for _, m in _sm]), ("M* 换上新指令后第 1 次", MS, [_swv(MSF, m, "to_new") for _, m in _sm]),
                                          ("vLLM-Omni 平时", VO_PALE, [_swv(VOF, m, "steady") for _, m in _sm]), ("vLLM-Omni 换后第 1 次", VO, [_swv(VOF, m, "to_new") for _, m in _sm])],
                    width=1060, height=340, ylabel="首 token 中位数（ms），换成约 3100 token 的新指令"),
            "第 7、14 次回答前只发新指令（不重发帧）。预热：换指令时立即用新指令算一遍，代价全部藏掉；不预热：新指令整段 prefill。", f"{SRC['switch']}/"))
_swrows = []
for instr in INSTRS:
    for lab, v, m in [("M* 视频流 + 预热", MSF, "vws+W"), ("vLLM-Omni 视频流 + 预热", VOF, "vws+W"), ("M* 视频流 不预热", MSF, "vws"), ("vLLM-Omni 视频流 不预热", VOF, "vws"),
                      ("M* realtime + 预热", MSF, "rt+W"), ("vLLM-Omni realtime + 预热", VOF, "rt+W"), ("M* realtime 不预热", MSF, "rt"), ("vLLM-Omni realtime 不预热", VOF, "rt"),
                      ("M* 聊天", MSF, "chat-sys"), ("vLLM-Omni 聊天", VOF, "chat-sys")]:
        r = swr(v, m, instr)
        if r:
            c = r["correct"]
            _swrows.append([INSTR_LAB[instr] if lab == "M* 视频流 + 预热" else "", lab, r["ttft"].get("steady"), r["ttft"].get("to_new"), r["ttft"].get("back"),
                            f"{c['sw_follow'][0]}/{c['sw_follow'][1]}", f"{c['all'][0]}/{c['all'][1]}"])
if _swrows:
    add('<details><summary>全部数字（点开）</summary>' + table(["指令", "做法", "平时", "换上新指令后", "换回 A 后", "换后跟随", "答对"], _swrows) + '</details>')
add('<div class="grid"><div class="card"><h4>结论</h4><ul><li>只发新指令就立即生效：所有格子换后第一次都按新指令答。</li>'
    '<li>预热把换指令的代价全部藏掉；换回用过的指令不多花时间（还在前缀缓存里）。</li></ul></div>'
    '<div class="card"><h4>不预热时 M* 多付约 100 ms（推断）</h4><ul><li>vLLM-Omni 每步最多 32768 token，新指令一步算完。</li>'
    '<li>M* 保持上游每步 1024，约 3700 token 分 4 步（12.2 的单步数据同理）。可以只对“未命中的大段”放宽预算（未做）。</li></ul></div></div>')

add(h2("s14", "14. 原生 M* 的崩溃与修复"))
add(fig(F.crash_seq_svg(), "原生 + 打开前缀缓存时，长指令第一次请求就让服务退出。最终版两处修复都在，每步预算保持 1024，全部会话没有出错。", "engine.py、micro_scheduler.py"))
_cr = [[INSTR_LAB[i], f"{CR[i]['s']}", f"{CR[i]['fail']}", S.esc(CR[i]["err"][:80]) or "—"] for i in INSTRS if i in CR]
add(table(["原生 + 前缀缓存（聊天接口）", "会话", "出错", "现象"], _cr or [["待测", "", "", ""]]))
_div = server_log_grep("ms-native-prefix", r"diverged|TP ranks", 1)
if _div:
    add(f'<p class="small">服务日志：<code>{S.esc(_div[0])}</code></p>')
add('<div class="grid"><div class="card"><h4>原因</h4><p>TP2 下非 0 号卡只能从“租约”拿前缀命中，租约是 0 号卡发这一步时才拿的、在量长度之后。所以分块时第 1 块按 0 命中切；发第 2 块时 0 号卡又租了一次，1 号卡已经存了第 1 块，接不住 → 两卡分叉。</p></div>'
    '<div class="card"><h4>两处修复（最终版都开）</h4><ul><li>一个 walk 的前缀命中只在第 1 块决定，后面的块不再租（4 行）。</li><li>0 号卡先拿租约再量长度，块从命中之后切起，分块照样命中（约 10 行）。</li></ul></div></div>')

add(h2("s15", "15. RTX 5880 调优表"))
add(table(["表", "M* 原生", "M* 最终", "vLLM-Omni 原生", "vLLM-Omni 最终"], [
    ["Thinker MoE", _no.format("没有"), _ok.format("有") + " configs/kernel_tables", _no.format("没有"), _ok.format("有") + " configs/vllm_tuned"],
    ["Thinker 注意力", "不查表（FlashInfer）", "不查表", "不查表", "不查表"],
    ["编码器 ragged 注意力", _no.format("没有"), "没有：视觉 head_dim 72 在 sm_89 无可用候选", "—", "—"],
]))

add(h2("s16", "16. 下一步"))
add(table(["对象", "改动", "预期"], [
    ["M*", "Thinker allreduce 用 PCIe 专用实现；分组图像行的位置在主机上算（10.3）", "已做：视频流 + 预热 −3 至 −11 ms"],
    ["M*", "交接期间 Thinker 先做与图无关的调度和 plan；编码输出 GPU 直传（12.4）", "交接 GPU 空闲 12–15 ms 中的一部分"],
    ["M*", "卡数对等部署：编码器与 Thinker 同卡时 rank 0 少捕获几档（如不捕获 batch 32）", "单路 2 卡不慢于 3 卡；3 路 2 卡比 3 卡慢（12.6），要追平需让编码与 Thinker 在同卡上重叠或补回档位"],
    ["M*", "未命中的大段放宽每步预算", "换指令（不预热）约 −100 ms"],
    ["M*", "档位按部署场景给（不只用 2 的幂）", "已验证（12.2）"],
    ["M*", "只出文字时编码器默认放空闲卡", "已验证：3 路明显更快（12.6）"],
    ["M*", "TP 前缀缓存修复合回上游", "多卡上“指令只发一次”才可用"],
    ["M*", "视频会话改成一个长请求（12.5）", "推算单路 5–10 ms；图形式独有"],
    ["vLLM-Omni", "realtime 回送条目不带图 / 关压缩 / 图像条目到达即解码（第 8 节）", "realtime 接近视频流"],
    ["vLLM-Omni", "视频流回答后取走帧、realtime 只渲染一遍", "本研究补丁已验证，值得提给上游"],
]))

add(h2("s17", "17. 附录：代码位置、数据、复现"))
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
    ["patches/g6final/vllm-omni-v0.34.0-final.patch（3 文件，+118 行）", "视频流 consume_frames / history_messages / prewarm；realtime single_render / prewarm", "会话字段"],
    ["配置", "configs/g6final/（mstar_final、mstar_native、mstar_native_prefix）、configs/kernel_tables、configs/vllm_tuned", ""],
]))
add(table(["数据", "目录", "脚本"], [
    ["单路", SRC["single"], "scripts/run_g6_final_cuda.sh"], ["3 路", SRC["multi"], "scripts/run_g6_final_multi_cuda.sh"],
    ["换指令", SRC["switch"], "scripts/run_g6_final_switch_cuda.sh"], ["nsys", f"{SRC['nsys']}、{SRC['nsys_final']}", "scripts/run_g6_nsys_cuda.sh"],
    ["vLLM-Omni 视频流 / realtime 分段", "results/g6-vo-iface、g6-vo-iface-nodeflate、g6-vo-iface-rtitem", "scripts/run_g6_final_cuda.sh（VO_SHIM=count DIAG=1）+ scripts/probes/g6_vo_iface.py；临时计时代码见各目录 diag-full.diff"],
    ["M* walk 计时", f"{SRC['single']}/ms-final/walks.json", "scripts/probes/g6_final_mstar_walks.py"],
    ["单步 prefill", f"results/g6-final-stepcost/{M}", "scripts/run_g6_step_cost_buckets_cuda.sh、run_g6_step_cost_vllm_tuned_cuda.sh"],
    ["A/B", SRC["ab"], "scripts/run_g6_final_cuda.sh（STATE=ms-final-nccl / ms-final-syncenc）"]]))
add('<p class="small">旧编号对照（只为对上以前的文档）：接口 = C7 + C8；编码器输出缓存 = M1；相邻图合成 = M3；预处理缓存 / 文件记忆 = M3b / M4；MoE 表 = K1；前缀修复 = F1 / F2；'
    'vLLM-Omni 视频流字段 = V4、换指令 = V3、realtime 字段 = V5。第二轮页面：old/g6_deep_dive_round2.html。</p>')
