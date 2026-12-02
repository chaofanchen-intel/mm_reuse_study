> **v1（已归档，2026-12-02）**：场景一至场景六的汇报文档（编译：`bash report/v1/build.sh`；图表脚本 `report/v1/figs/*.py`）。后续汇报从 v2 重新开始（`report/v2/`），本目录不再修改。

# 汇报文档：多模态输入复用（M* 与 vLLM-Omni）

16:9 幻灯片（Beamer + XeLaTeX），版式、配色与宏沿用 `mstar_xpu/report`（`common.tex`、`deck.tex`）。
听众为团队内部的会议参与者：正文只放结论、方法、数据与依据，不写过程叙事。

```
report/
├── main.tex                 封面与章节顺序
├── common.tex / deck.tex    共用的字体、配色、宏 / 幻灯片版式（与 mstar_xpu/report 相同）
├── chapters/
│   ├── 00_summary.tex       一页看懂（场景 → 改动 → 效果 → 与 vLLM-Omni 比）；四条结论
│   ├── 01_background.tex    要解决的问题（可复用的部分，示意图）；walk 与 step（两框架执行结构图）；场景与术语
│   ├── 02_scenarios.tex     每个场景“问题 → 改动 → 效果图”，每项改动一页改动前后对比图（M1、W、M3、M3b/M4、C1、C2、C4；C3 在 3 路摄像头页）；改动一览
│   ├── 03_gap.tex           M* 为什么仍慢：差距总览（哑铃图）、一次重复提问的时间线、多出的 walk 从哪来、一个 walk 的开销、怎么去掉
│   ├── 04_assessment.tex    图调度做复用的容易与难；后续工作与未决问题
│   └── 05_appendix.tex      A 全部数据表；B 测量方法与闸门；C 配置、开关、补丁规模、复现命令
├── build.sh                 用 Tectonic（或 latexmk + XeLaTeX）编译 main.pdf
└── main.pdf                 编译产物
```

## 编译

```bash
bash report/build.sh        # 需要 tectonic（~/.local/bin/tectonic）或 latexmk + XeLaTeX
```

## 数字从哪来

数字为手工录入（本项目的结果是 Markdown 汇总表，不是统一的 `timings.csv`），每个表格的来源如下。修改结果后需要同步更新。

| 幻灯片 | 来源 |
|---|---|
| 结论、节省量、场景分析 | `docs/v1/DESIGN.md` 第 1、4、5 节；节省量为同一表格的差值 |
| 摄像头流逐项改动（48 帧 W 臂） | `results/g3-stream/5880/summary-wfix.md`（上游、M1）、`summary-m4.md`、`NOTES.md` 的 C1 / C2 / C4 轮 |
| 一次重复提问的时间线 | `results/g4-bagel-upload/B70/NOTES.md`（节点耗时中位数）；`results/smoke/B70/mstar/image-end-pool/NOTES.md` |
| 一个 walk 的开销、830 ms 拆分 | `results/smoke/5880/mstar/c1-profile/NOTES.md`；`results/smoke/5880/mstar/m4-profile/NOTES.md`（各段取区间中点） |
| walk 的来源 | `external/mstar/mstar/model/qwen3_omni/qwen3_omni_model.py` 的 `_thinker_steps`；`bagel/bagel_model.py` 文件头 |
| 改动一览、开关与补丁行数 | `docs/v1/DESIGN.md` 第 3 节；`patches/v1/README.md` |
| BAGEL S1–S4（B70） | `results/g1/B70/summary.md`（中位数 TTFT，列 `enc0-pfx1`、`m1-pfx1`、`vllm-omni/pfx1`） |
| BAGEL 先上传后提问 | `results/g4-bagel-upload/5880/summary.md`、`results/g4-bagel-upload/B70/summary.md` |
| 摄像头流（W/Q 臂，TTFT） | `results/g3-stream/5880/summary-c4.md` |
| 多会话 | `results/e2-multi/5880/summary.md` |
| 场景五（常驻指令 + 视频流）全部图表与附录 A6/A7 | 由 `report/figs/g5_figs.py` 从 `results/g5-long/5880/summary.json` 生成 `chapters/g5_figs.tex`（不手工录入；改结果后重跑该脚本）；文字中的数与次数表来自同一文件，说明见 `results/g5-long/5880/NOTES.md` |
| C6 | `results/g5-long/5880/summary.md`、`exact/`（逐字对照） |
| 场景五（续）帧有上限三页与附录 A8/A9 | 由 `report/figs/g5c_figs.py`（复用 `g5_figs.py` 的画图函数）从 `results/g5-window/5880/summary.json` 生成 `chapters/g5c_figs.tex`；说明见 `results/g5-window/5880/NOTES.md` |
| 场景六（指令只给一次、之后只推帧）三页与附录 A10 | 由 `report/figs/g6_figs.py` 从 `results/g6-instr-once/5880/summary.json` 生成 `chapters/g6_figs.tex`；说明见 `results/g6-instr-once/5880/NOTES.md` |
| 配置与复现命令 | `configs/`、`scripts/`、`docs/v1/DESIGN.md` 第 7、8 节 |

## 写作约定

- 框架名统一为 M\* 与 vLLM-Omni；机器名为 5880（CUDA）与 B70（Intel XPU）。
- 数字写作“中位数（ms）”；分辨率格式为 512 / 980；两台机器的数字用 5880 / B70 分开写。
- 不在正文中写同事的任务、其他用户占用的卡、显存数字或内部的修订过程。
- 错误或有争议的数据在正文中说明原因（例如错答的颜色、KV 池满），不使用“作废”一类的判断词。
- 配色：M* 改动后为 Teal（0054AE），M* 改动前为 Blue（0092C2），vLLM-Omni 为 Orange（D9730D）。原紫色 6515AD 与 Teal 在红绿色弱下无法区分，已替换；三色经色觉校验通过。
- 图表用 TikZ 直接绘制，柱状图从 0 起；超出范围的柱截断并标数值，不用对数轴画柱。
