# 汇报文档：多模态输入复用（M* 与 vLLM-Omni）

16:9 幻灯片（Beamer + XeLaTeX），版式、配色与宏沿用 `mstar_xpu/report`（`common.tex`、`deck.tex`）。
听众为团队内部的会议参与者：正文只放结论、方法、数据与依据，不写过程叙事。

```
report/
├── main.tex                 封面与章节顺序
├── common.tex / deck.tex    共用的字体、配色、宏 / 幻灯片版式（与 mstar_xpu/report 相同）
├── chapters/
│   ├── 00_summary.tex       结论；阅读指南（编号、臂与机器）
│   ├── 01_background.tex    问题与比较对象；五类可复用机制；两个框架的执行结构
│   ├── 02_changes.tex       M* 改动的三层结构；改动一览；测量方法与闸门
│   ├── 03_bagel.tex         BAGEL 图生文 S1–S4（B70）；先上传后提问（5880 / B70）
│   ├── 04_stream.tex        摄像头流 TTFT 图与数据（G3）；多会话与编码器放置（E2）
│   ├── 05_analysis.tex      同框架节省量；各场景表现与原因；图调度的容易与代价
│   ├── 06_next.tex          待做；未决问题
│   └── 07_appendix.tex      A 配置与版本；B 开关与补丁规模；C 复现命令与结果位置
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
| 结论、节省量、场景分析 | `docs/DESIGN.md` 第 1、4、5 节；节省量为同一表格的差值 |
| 改动一览、开关与补丁行数 | `docs/DESIGN.md` 第 3 节；`patches/README.md` |
| BAGEL S1–S4（B70） | `results/g1/B70/summary.md`（中位数 TTFT，列 `enc0-pfx1`、`m1-pfx1`、`vllm-omni/pfx1`） |
| BAGEL 先上传后提问 | `results/g4-bagel-upload/5880/summary.md`、`results/g4-bagel-upload/B70/summary.md` |
| 摄像头流（W/Q 臂，TTFT） | `results/g3-stream/5880/summary-c4.md` |
| 多会话 | `results/e2-multi/5880/summary.md` |
| 配置与复现命令 | `configs/`、`scripts/`、`docs/DESIGN.md` 第 7、8 节 |

## 写作约定

- 框架名统一为 M\* 与 vLLM-Omni；机器名为 5880（CUDA）与 B70（Intel XPU）。
- 数字写作“中位数（ms）”；分辨率格式为 512 / 980；两台机器的数字用 5880 / B70 分开写。
- 不在正文中写同事的任务、其他用户占用的卡、显存数字或内部的修订过程。
- 错误或有争议的数据在正文中说明原因（例如错答的颜色、KV 池满），不使用“作废”一类的判断词。
