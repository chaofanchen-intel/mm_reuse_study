"""在 g6_deep_dive.html 的副本上加“语音输出”一节，生成 g6_deep_dive_speech.html。
原页面、build.py、page_body.py 都不动。
数据：results/speech-static、speech-static-graph、speech-static-c4（python3 -m bench.static_qa_summary 汇总）。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import svg as S  # noqa: E402
from svg import MS, VO  # noqa: E402

SRC = os.path.join(HERE, "g6_deep_dive.html")
DST = os.path.join(HERE, "g6_deep_dive_speech.html")
GRAY_EAGER = "#9aa5b4"
MS_C4 = "#134e4a"


def fig(svg_html, cap, src=""):
    s = f'<div class="small">来源：{src}</div>' if src else ""
    return f'<figure class="diagram">{svg_html}<figcaption>{cap}</figcaption>{s}</figure>'


def table(head, body):
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    return f'<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


SER = [
    ("vLLM-Omni（3 卡）", VO, [50, 166]),
    ("M*：语音部分不建图（临时办法）", GRAY_EAGER, [172, 643]),
    ("M*：建图，首块 12 帧（默认）", MS, [171, 256]),
    ("M*：建图，首块 4 帧", MS_C4, [173, 228]),
]
chart = S.grouped(["提问后到第一个文字", "提问后到第一段语音"], SER, width=1060, height=360,
                  ylabel="毫秒（中位数，越低越好）")

gap = S.grouped(["第一个文字 → 第一段语音"],
                [("vLLM-Omni", VO, [116]), ("M* 首块 12 帧", MS, [85]), ("M* 首块 4 帧", MS_C4, [56])],
                width=520, height=300, ylabel="毫秒")

sec = []
sec.append('<h2 id="s18">18. 语音输出（视频进、语音出）</h2>')
sec.append('<div class="callout"><ul>'
           '<li><b>同一场景连续提问时，M* 出第一段语音比 vLLM-Omni 慢 62–90 ms</b>（228–256 对 166 ms，两边各 3 张卡、各 57 次回答、文字全部答对）；'
           '第一个文字慢约 120 ms（171 对 50）。</li>'
           '<li>M* 从“第一个文字”到“第一段语音”只要 56–85 ms，vLLM-Omni 要 116 ms：<b>语音这一段 M* 更快，慢在前面的文字</b>。</li>'
           '<li>慢的原因已查到：M* 只要请求带语音输出，就把<b>前缀缓存整个关掉</b>，每次回答把整段提示重新算一遍（<code>mstar/conductor/conductor.py:1466</code>）；'
           'vLLM-Omni 的前缀缓存连语音那一级需要的数据也一起缓存，不受影响。</li>'
           '<li>只出文字时 M* 是 87 ms、vLLM-Omni 是 51 ms：命中缓存的路径上 M* 本来就慢约 37 ms，开了语音后差距扩大到 120 ms。</li>'
           '</ul></div>')
sec.append('<h3>18.1 结果</h3>')
sec.append(fig(chart,
               "同一场景：先推 4 帧，再连续问 20 个不同的问题（每次等上一个答完再隔 1 秒）；3 个会话，共 57 次命中缓存后的回答。指令是一句话。",
               "results/speech-static、speech-static-graph、speech-static-c4（python3 -m bench.static_qa_summary）"))
sec.append(table(
    ["配置", "卡数", "第一个文字", "第一段语音", "第一段语音（p90）", "语音时长（秒）"],
    [["vLLM-Omni（Thinker TP2 + Talker / Code2Wav 同卡）", "3", "50", "166", "176", "0.54"],
     ["M*：语音部分不建图（5880 上的临时办法，不公平）", "3", "172", "643", "812", "0.54"],
     ["M*：语音部分建图，首块 12 帧（默认）", "3", "171", "256", "274", "0.70"],
     ["M*：语音部分建图，首块 4 帧", "3", "173", "228", "231", "0.62"],
     ["只出文字：vLLM-Omni / M*", "3 / 3", "51 / 87", "–", "–", "–"]]))
sec.append('<p class="small">语音时长不同是 Talker 采样随机造成的，没有逐条听音频内容，只检查了有语音、有长度、文字答案正确。</p>')
sec.append('<h3>18.2 语音之后各段的耗时</h3>')
sec.append(fig(gap, "第一个文字到第一段语音的间隔（Talker 出第一块语音码、Code2Wav 转成波形）。", "同上"))
sec.append('<h3>18.3 M* 慢在哪里（已查实）</h3>')
sec.append(table(
    ["现象", "只出文字", "文字 + 语音", "说明"],
    [["Thinker 的 prefill 次数 / 每次", "1 次，约 44 ms", "2 次，每次约 61–65 ms", "没有命中缓存，整段提示分两块算（先 1024 token，再算剩下的）"],
     ["命中缓存的 token（调试日志，文字请求）", "1152 / 1236", "0", "调试日志：语音请求“没有可用的缓存标签”"],
     ["Thinker → Talker 传输", "无", "约 4.8 MiB（约 1200 行）", "Talker 要用 Thinker 每个 token 的隐状态"],
     ["回答总耗时（服务端）", "约 88 ms", "约 248 ms", "含 Talker 约 7–10 步，每步约 9 ms"]]))
sec.append('<ul>'
           '<li><b>原因（代码）：</b>M* 的 Talker 和 Code2Wav 是“流式分区”。只要这两个分区的计划不为空（即请求要语音），'
           '<code>conductor.py:1466-1468</code> 就把 <code>prefix_cache</code> 置为 False；随后 <code>kv/manager.py</code> 的 <code>_keyed_label</code> 返回空，命中数为 0。'
           '只出文字的请求这两个分区为空，缓存保持开启。</li>'
           '<li><b>为什么不是随手能开：</b>命中缓存后 Thinker 不再算那一段 token，Talker 就拿不到这一段的隐状态；'
           'M* 的 Talker 自己的 KV 也没有按内容做键。要开，得把隐状态按 128 token 一页一起缓存，或让 Talker 的 KV 也能按内容命中（预计是多天工作，<b>未验证</b>）。</li>'
           '<li><b>vLLM-Omni 怎么处理：</b>它有“按行缓存阶段输出”的前缀缓存（<code>worker_v2/prefix_cache.py</code>，Qwen3-Omni 声明了 <code>supports_mrv2_prefix_cache_outputs = True</code>，'
           '<code>qwen3_omni.py:297</code>），Thinker 命中时把缓存的隐状态行合并回去，Talker 的输入保持完整。</li>'
           '<li><b>推断（未测）：</b>指令很长（如约 3100 token）时，M* 每次语音回答会把指令也重新算一遍，差距会比一句话指令大得多。这一条下次补测。</li>'
           '</ul>')
sec.append('<h3>18.4 M* 为这次测试改了什么（研究补丁）</h3>')
sec.append(table(
    ["改动", "作用", "状态"],
    [["Rust 视频会话接口支持 <code>modalities: [text, audio]</code>，把语音块按 vLLM-Omni 的 <code>response.output_audio.delta</code> 格式回送", "两边用同一个客户端、同一种消息", "仅本研究，未提上游"],
     ["Talker 里 <code>cp_linear</code> 核函数遇到共享内存不足（5880 为 99 KB，核函数按 H200 调的）就降档重试", "语音部分才能在 5880 上建 CUDA 图；H200 行为不变", "已通过 <code>ruff</code>；没跑单元测试"],
     ["可选：<code>codec_chunk_schedule: [4, 8, 13]</code>（首块 4 帧）", "第一段语音早约 28 ms，换取多一块", "配置 <code>configs/g6final/mstar_final_pcie_c4.yaml</code>"]]))
sec.append('<h3>18.5 没有测的</h3>'
           '<ul><li>很长指令下的语音回答（见上，推断）。</li><li>打断（回答到一半被新问题打断）和连续两次回答排队。</li>'
           '<li>多会话同时出语音时两边的容量。</li><li>语音内容的质量。</li><li>开启历史文本（<code>history_messages</code> 为 2）两边都没有变差，数字与上表基本相同。</li></ul>')

s = open(SRC).read()
new = "".join(sec)
# 1. 新一节放在页脚之前
i = s.index("<footer>")
s = s[:i] + new + s[i:]
# 2. 目录
a = '<li><a href="#s17">17. 附录：代码位置、数据、复现</a></li>'
assert a in s
s = s.replace(a, a + '<li><a href="#s18">18. 语音输出（视频进、语音出）</a></li>', 1)
# 3. 结论部分的提醒
a = '<div id="p1"></div>'
j = s.index('<figure class="diagram">', s.index(a))
note = ('<div class="callout"><b>语音输出（第 18 节）：</b>以上数字是只出文字。要语音时，同一场景连续提问 M* 的第一段语音比 vLLM-Omni 慢 62–90 ms，'
        '原因是 M* 在语音请求上关了前缀缓存；从第一个文字到第一段语音 M* 反而更快。</div>')
s = s[:j] + note + s[j:]
# 4. 第 4 节里“语音部分”一行
a = "<td>两边都不跑</td>"
assert s.count(a) == 1
s = s.replace(a, "<td>两边都不跑（出语音时的情况见第 18 节）</td>")
# 5. 第 16 节表末加一行
a = "<td>realtime 接近视频流</td></tr>"
k = s.index('<h2 id="s16">')
m = s.index("</tbody>", k)
s = s[:m] + ("<tr><td>M*</td><td>语音请求也开前缀缓存（缓存隐状态行，或让 Talker 的 KV 能按内容命中）（18.3）</td>"
             "<td>语音回答第一个文字由约 171 回到约 90 ms</td></tr>") + s[m:]
# 6. 页脚
s = s.replace("<footer>生成：report/v2/deep/build.py", "<footer>生成：report/v2/deep/build.py + add_speech.py（第 18 节）", 1)
open(DST, "w").write(s)
print(DST, len(s))
