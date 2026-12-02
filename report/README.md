# 汇报文档

16:9 幻灯片（Beamer + XeLaTeX），版式、配色与宏沿用 `mstar_xpu/report`（`common.tex`、`deck.tex`）。

| 目录 | 内容 |
|---|---|
| `v2/` | **当前**。只讲一个场景：指令只给一次、之后只推帧（Qwen3-Omni 与 BAGEL，M\* 与 vLLM-Omni）；M\* 的 v2 补丁；三件遗留问题（原生 M\* 崩溃、vLLM-Omni realtime 慢约 50 ms、M\* 预热慢的去向） |
| `v1/` | 归档。场景一到六、v1 全部补丁与分析（2026-11-30 / 12-02 版），说明见 `v1/README.md` |

## v2

```
report/v2/
├── main.tex                 封面与章节顺序
├── common.tex / deck.tex    版式（与 v1 相同）
├── chapters/
│   ├── 00_summary.tex       场景与结论（问题 → 回答）；Qwen3-Omni 主图
│   ├── 01_scenario.tex      各接口怎么做到；指令的缓存怎么复用
│   ├── 02_qwen.tex          M* 需要哪些改动（逐项叠加）；v2 补丁清单
│   ├── 03_bagel.tex         BAGEL
│   ├── 04_issues.tex        三件遗留问题
│   ├── 05_appendix.tex      全部数据表、方法、复现
│   ├── figs.tex             图表与数据表宏（生成，勿手改）
│   └── numbers.tex          正文引用的 BAGEL 结论
├── figs/g6v2_figs.py        读 results/g6-v2/5880/summary.json 生成 chapters/figs.tex
└── build.sh
```

编译：

```bash
scripts/summarize_g6_v2.sh                    # 合并记录 → results/g6-v2/5880/summary.{md,json}
envs/mstar/bin/python report/v2/figs/g6v2_figs.py
bash report/v2/build.sh
```

数字来源：图与附录表全部由 `summary.json` 生成；正文里的其余数字（崩溃次数、realtime 计时、单步 prefill、单层 MoE）的来源写在各页页脚，并汇总在 `results/g6-v2/NOTES.md`。
