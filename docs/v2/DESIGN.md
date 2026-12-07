# 多模态复用实验 v2：指令只给一次，之后只推帧

v1（场景一到六、全部补丁与汇报）已归档：`docs/v1/DESIGN.md`、`patches/v1/`、`report/v1/`。v2 只做下面这一个场景，补丁、汇报、结果都从这里重新开始。

## 1. 场景

1. 第一次请求：指令 + 开头几帧。
2. 之后客户端**不再发任何文本**，只推帧（每秒 2 帧，帧到就发）。
3. 每次回答沿用第一次的指令；只算上次回答之后新到的帧，处理过的帧不再参与。
4. 客户端**不重发**“指令 + 全部帧”。指令只在服务端存一份，指令的 KV 由服务端缓存复用。

不是本场景：v1 的场景五（G5 / G5b / G5c）——客户端每秒用聊天接口整包重发“系统提示 + 指令 + 全部帧”，服务端靠缓存跳过。v2 不含这类改动（v1 的 C4 发引用、C6 预热组）。

## 2. 要回答的问题

| # | 问题 |
|---|---|
| Q1 | 后续只来帧时，能否沿用最初的指令？指令的 KV 能否复用？ |
| Q2 | 原生支持还是要改代码？用哪个接口？ |
| Q3 | M\* 打补丁后与 vLLM-Omni 比怎么样（首 token 时延、正确率）？ |
| Q4 | 换成 BAGEL-7B-MoT（image→text）是否同样能做？ |
| Q5 | 三件 v1 留下的事：原生 M\* 崩溃的触发条件；vLLM-Omni `/v1/realtime` 为什么比它自己的聊天接口慢约 50 ms；M\* 预热时慢的 26–37 ms 花在哪里。 |

## 3. 各接口怎么做到（代码依据）

| 框架 / 接口 | 指令 | 帧 | 谁触发回答 | 旧帧 | 原生？ |
|---|---|---|---|---|---|
| vLLM-Omni `/v1/realtime` | `session.update.instructions`，只发一次 | 每帧一条 `conversation.item.create` | 客户端发 `response.create`（不带文本） | 回答后客户端 `conversation.item.delete` | 原生（`entrypoints/openai/realtime/connection.py`） |
| vLLM-Omni `/v1/video/chat/stream` | `session.config.system_prompt`，只发一次 | `video.frame` | 客户端发 `video.query`（空文本；Qwen 的 `should_trigger_turn` 恒为 False） | `max_frames=2` 缓冲只留 2 帧 | 原生（`serving_video_stream.py`，`QwenOmniStreamingVideoHandler`）；帧到达时服务端预热 |
| M\* 原生 | — | — | — | — | 不支持：`/v1/realtime` 只接音频，没有视频会话接口 |
| M\* + v2 补丁 C7 `/v1/video/stream` | `session.config.instructions`，只发一次 | `video.frame` | **服务端每 2 帧自动回答**，客户端不发任何触发 | 回答后清空 | 补丁（Rust 前端，199 行）；可选 `prewarm`：攒够前每来一帧先算 [指令 + 已到的帧] |

指令的 KV 复用在所有做法里都靠服务端原生的前缀缓存（指令总在提示开头，按整块命中：vLLM-Omni 64 token 一块，M\* 128 token 一页）。约 20 token 的短指令不到一块，不缓存（本来也几乎不花时间）。

## 4. v2 补丁（`patches/v2/`）

| 编号 | 内容 | 为什么 |
|---|---|---|
| M0 | Qwen3-Omni Talker / Code2Wav 不建 CUDA 图（`MSTAR_SPEECH_NODES_EAGER=1`） | 5880 上 Talker 的 Triton 核超共享内存上限，不开则启动失败；与复用无关 |
| C7 | Rust 前端 `/v1/video/stream`：指令只发一次、之后只推帧、每 N 帧自动回答 | M\* 没有视频会话接口 |
| M1 / M3 / M3b / M4 | v1 的编码结果缓存、相邻图合成一次编码、预处理缓存、媒体键 | 逐项叠加（6.2）证明有用：很长指令 不预热 / 预热 253 / 226 → 182 / 138 ms |
| K1 | RTX 5880 的 fused MoE 分块表（`mstar/kernels/tables/moe_gemm/NVIDIA_RTX_5880_Ada_Generation.json`） | 上游只有 H100 / H200 / B300 / GB200 的表，5880 用默认分块，prefill 慢（第 7.3 节） |
| 配置 | Thinker 每步预算 16384（`configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml`） | 避开原生 TP2 前缀缓存的崩溃（第 7.1 节）；不是代码补丁 |

v1 的 C1 / C2 试过（逐项叠加 d），本场景没有收益（不预热慢 11–17 ms，预热持平），不进 v2。生成：`python scripts/patches/v2/make_mstar_v2.py --upto M4`。

### vLLM-Omni 补丁 V2（BAGEL 一个提示放多张图）

上游不能一次看 2 帧，原因两处：上限写死 1 张；聊天模板让几张图的 token 连成一段，位置计算把整段合成一个位置（几张图共用一个位置）。V2（14 行）：上限可配（`VLLM_OMNI_BAGEL_MAX_IMAGES`，默认 1），按每张图的起点断开位置。见 `patches/v2/README.md`、`results/g6-v2/NOTES.md`。

## 5. 方法

- 客户端 `bench/instr_once.py`：`--mode msess`（M\* C7）、`rt`、`vws`（vLLM-Omni），对照 `chat-sys`（聊天接口，指令每次重发、只带新帧）。`rt` 显式设 `truncation=disabled`：默认自动截断在 80% 预算触发，xlong 会丢掉唯一图像；超过真实模型上限时则报错，不静默丢帧。
- 负载：640x480 JPEG，2 fps，每秒换一种颜色（每次回答的两帧颜色不同），答“最新一帧的颜色”；20 s，约 20 次回答；max_tokens 8，temperature 0。指令 short / long / xlong（约 20 / 805 / 3136 token，`bench/monitor_texts.py` 任务 A）。
- 指标：首 token 时延（从凑满一轮的那一帧发出、或触发消息发出算起），稳态 = 除第一次以外的中位数；每请求前缀命中 token（`/metrics` 差值）；正确率。
- 每格 3 个会话。所有记录 `gpu_foreign_procs` 为空才算数。
- 机器：RTX 5880 Ada（48 GB）。Qwen3-Omni：vLLM-Omni Thinker TP2（2 卡），M\* Thinker TP2 + 编码器（3 卡）。BAGEL：M\* 1 卡，vLLM-Omni 2 卡（阶段 0 与 DiT 各一张）。
- 版本：M\* v0.3.0（`d9fd26d7`），vLLM-Omni v0.34.0。
- B70 XPU 复测（6.3x）：Arc Pro B70 ×3；M\* 1 卡，vLLM-Omni 2 卡。主对比沿用每秒 1 帧、每帧回答一次，另测 M\* 每次 2 帧；M\* 使用独立干净 worktree `external/mstar-v2` 和完整 v2 补丁。

## 6. 实验

| 编号 | 内容 | 脚本 | 结果目录 |
|---|---|---|---|
| 6.1 | Qwen3-Omni：vLLM-Omni 两个原生接口 | `scripts/run_g6_instr_once_cuda.sh`（`PHASES=vo`） | `results/g6-instr-once/5880/vllm-omni` |
| 6.2 | Qwen3-Omni：M\* C7 逐项叠加（a0 C7 / a +K1 / b +M1 / c +M3·M3b·M4 / d +C1·C2） | `scripts/run_g6_v2_ablation_cuda.sh` | `results/g6-v2-ablation/5880` |
| 6.2b | Qwen3-Omni：M\* v2（上游 v0.3.0 干净检出 + v2 补丁，`external/mstar-v2`） | `scripts/run_g6_v2_final_cuda.sh` | `results/g6-v2/5880/mstar-v2` |
| 6.3 | BAGEL：两框架（vLLM-Omni 的 BAGEL 每个提示最多 1 张图，所以每帧回答一次；M\* 另测每次 2 帧） | `scripts/run_g6_v2_bagel_cuda.sh` | `results/g6-v2-bagel/5880` |
| 6.3x | BAGEL：B70 XPU 复测 6.3，M\* C7 对比 vLLM-Omni | `scripts/run_g6_v2_bagel_xpu.sh` | `results/g6-v2-bagel/B70` |
| 6.4 | 三件事的诊断 | 见第 7 节 | `results/g6-crash*`、`results/g6-diag`、`results/g6-step-cost` |

## 7. 三件事（Q5）

数字与来源见 `results/g6-v2/NOTES.md`。

### 7.1 原生 M\* 崩溃的触发条件

方法：同一批会话（聊天接口与 C7，长 / 很长指令）在不同服务配置上跑，每个会话后查服务是否活着（`scripts/run_g6_crash_probe_cuda.sh`）；再临时给 KV 管理器加日志（`results/g6-diag/kv-diag.diff`，已还原）看两卡的租约与提交顺序。

结论：Thinker 每步预算 1024，指令 + 帧超过 1024 token 时分步 prefill；rank 0 在第 1 步还没提交时又为后一步发出前缀租约，rank 1 已按没有租约存了 1024 token，`adopt_cached_prefix` 判定两卡不一致、退出。默认 5/5 崩，预算 16384 0/18，关投机调度 0/4。v2 用预算 16384 避开（指令 + 2 帧一步算完）。

### 7.2 vLLM-Omni `/v1/realtime` 比聊天接口慢约 50 ms

方法：临时计时（`results/g6-diag/rt-trace.diff`，已还原），并用一个开关跳过 token 长度探测，三种做法交替各 3 个会话。

结论：`_handle_response_create` 每次先 `_truncate_prompt_items`（把整段会话渲染成提示算长度）再 `_build_full_prompt`（再渲染一遍），各约 30 ms。跳过探测 212 → 180 ms（聊天 158）。剩下约 22 ms 未拆。

### 7.3 M\* 预热慢的 26–37 ms

方法：不带缓存的单步 prefill（`bench/step_cost.py`，文本 60–600 词、1–2 张图，max_tokens 1）两框架对比；-O2 编译；单层 MoE 计时（`scripts/probes/moe_prefill_bench.py`）；在本机扫 moe_gemm 表（`scripts/run_g6_kernel_sweep_cuda.sh`）。

结论：上游没有 RTX 5880 的 fused MoE 表，用默认分块；单层 300 token 1.31 → 0.82 ms（vLLM 0.89）。场景里只加表：预热 −23–25 ms；v2 全部补丁后与 vLLM-Omni 基本持平。-O2 无变化。单步仍慢 15–36 ms（注意力核也无表，扫描未产出）。

## 8. 复现

```bash
scripts/run_g6_instr_once_cuda.sh          # 6.1（PHASES=vo）
scripts/run_g6_v2_ablation_cuda.sh         # 6.2
git -C external/mstar worktree add --detach ../mstar-v2 d9fd26d7 && git -C external/mstar-v2 apply ../../patches/v2/mstar-v0.3.0-v2.patch
(cd external/mstar-v2/rust/server && cargo build --release --locked) # C7 Rust 前端（XPU）
scripts/run_g6_v2_final_cuda.sh            # 6.2b（用 external/mstar-v2）
scripts/run_g6_v2_bagel_cuda.sh            # 6.3
scripts/run_g6_v2_bagel_xpu.sh             # 6.3x（需要 1 张 M* 卡和 2 张 Omni 卡空闲）
scripts/run_g6_v2_bagel2_cuda.sh           # 6.3b BAGEL 一次 2 帧（vLLM-Omni 先打 patches/v2/vllm-omni-v0.34.0-v2.patch）
scripts/run_g6_crash_probe_cuda.sh         # 7.1
scripts/run_g6_step_cost_tuned_cuda.sh     # 7.3
python scripts/patches/v2/make_mstar_v2.py # 补丁
scripts/summarize_g6_v2.sh && envs/mstar/bin/python report/v2/figs/g6v2_figs.py && bash report/v2/build.sh   # 汇报
```
