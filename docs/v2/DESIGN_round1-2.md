# 多模态复用实验 v2：指令只给一次，之后只推帧

v1（场景一到六、全部补丁与汇报）已归档：`docs/v1/DESIGN.md`、`patches/v1/`、`report/v1/`。v2 只做下面这一个场景，补丁、汇报、结果都从这里重新开始。

## 1. 场景

1. 第一次请求：指令 + 开头几帧。
2. 之后客户端**不再发任何文本**，只推帧（每秒 2 帧，帧到就发）。
3. 每次回答沿用第一次的指令；只算上次回答之后新到的帧，处理过的帧不再参与。
4. 客户端**不重发**“指令 + 全部帧”。指令只在服务端存一份，指令的 KV 由服务端缓存复用。
5. 中途可以换指令：客户端只发一条新指令（不带帧、不重发旧帧），之后照旧只推帧，每次回答改用新指令（第 8 节）。

不是本场景：v1 的场景五（G5 / G5b / G5c）——客户端每秒用聊天接口整包重发“系统提示 + 指令 + 全部帧”，服务端靠缓存跳过。v2 不含这类改动（v1 的 C4 发引用、C6 预热组）。

## 2. 要回答的问题

| # | 问题 |
|---|---|
| Q1 | 后续只来帧时，能否沿用最初的指令？指令的 KV 能否复用？ |
| Q2 | 原生支持还是要改代码？用哪个接口？ |
| Q3 | M\* 打补丁后与 vLLM-Omni 比怎么样（首 token 时延、正确率）？ |
| Q4 | 换成 BAGEL-7B-MoT（image→text）是否同样能做？ |
| Q6 | 中途换指令：各接口能否只发新指令就生效？换上新指令的那次回答慢多少，能否藏掉？ |
| Q5 | 三件 v1 留下的事：原生 M\* 崩溃的触发条件；vLLM-Omni `/v1/realtime` 为什么比它自己的聊天接口慢约 50 ms；M\* 预热时慢的 26–37 ms 花在哪里。 |

## 3. 各接口怎么做到（代码依据）

| 框架 / 接口 | 指令 | 帧 | 谁触发回答 | 旧帧 | 原生？ |
|---|---|---|---|---|---|
| vLLM-Omni `/v1/realtime` | `session.update.instructions`，只发一次 | 每帧一条 `conversation.item.create` | 客户端发 `response.create`（不带文本） | 回答后客户端 `conversation.item.delete` | 原生（`entrypoints/openai/realtime/connection.py`） |
| vLLM-Omni `/v1/video/chat/stream` | `session.config.system_prompt`，只发一次 | `video.frame` | 客户端发 `video.query`（空文本；Qwen 的 `should_trigger_turn` 恒为 False） | `max_frames=2` 缓冲只留 2 帧 | 原生（`serving_video_stream.py`，`QwenOmniStreamingVideoHandler`）；帧到达时服务端预热 |
| M\* 原生 | — | — | — | — | 不支持：`/v1/realtime` 只接音频，没有视频会话接口 |
| M\* + v2 补丁 C8 `/v1/video/chat/stream`、`/v1/realtime?duplex=0` | 与 vLLM-Omni 两个接口的消息完全相同 | 同左 | 同左（客户端触发） | 视频流：`consume_frames`；realtime：客户端 delete | 补丁（2026-12-16，Rust，`video_session.rs` +371 行）；用于同接口对比（6.7） |
| M\* + v2 补丁 C7 `/v1/video/stream` | `session.config.instructions`，只发一次 | `video.frame` | **服务端每 2 帧自动回答**，客户端不发任何触发 | 回答后清空 | 补丁（Rust 前端，229 行）；可选 `prewarm`：攒够前每来一帧先算 [指令 + 已到的帧]；中途 `session.update` 换指令（第 8 节） |

指令的 KV 复用在所有做法里都靠服务端原生的前缀缓存（指令总在提示开头，按整块命中：vLLM-Omni 64 token 一块，M\* 128 token 一页）。约 20 token 的短指令不到一块，不缓存（本来也几乎不花时间）。

## 4. v2 补丁（`patches/v2/`）

| 编号 | 内容 | 为什么 |
|---|---|---|
| M0 | Qwen3-Omni Talker / Code2Wav 不建 CUDA 图（`MSTAR_SPEECH_NODES_EAGER=1`） | 5880 上 Talker 的 Triton 核超共享内存上限，不开则启动失败；与复用无关 |
| C7 | Rust 前端 `/v1/video/stream`：指令只发一次、之后只推帧、每 N 帧自动回答；`session.update` 中途换指令（帧保留，开预热时立即预热新指令） | M\* 没有视频会话接口 |
| M1 / M3 / M3b / M4 | v1 的编码结果缓存、相邻图合成一次编码、预处理缓存、媒体键 | 逐项叠加（6.2）证明有用：很长指令 不预热 / 预热 253 / 226 → 182 / 138 ms |
| K1 | RTX 5880 的 fused MoE 分块表（`mstar/kernels/tables/moe_gemm/NVIDIA_RTX_5880_Ada_Generation.json`） | 上游只有 H100 / H200 / B300 / GB200 的表，5880 用默认分块，prefill 慢（第 7.3 节） |
| 配置 | Thinker 每步预算 16384（`configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml`） | 避开原生 TP2 前缀缓存的崩溃（第 7.1 节）；不是代码补丁 |
| C8（12-16） | Rust 前端：`/v1/video/chat/stream`（vLLM-Omni 视频流协议，会话字段 `prewarm` / `consume_frames` / `history_messages`）与 `/v1/realtime?duplex=0`（半双工 realtime：`conversation.item.create` 图像、`response.create`、`prewarm`） | 同一接口、同一客户端比两框架（6.7）；上游 M\* realtime 是只收音频的全双工通话 |
| F1（12-16） | `engine.decide_cached_prefix`：一个 walk 的前缀命中只在第 1 块决定，后续块不再租（+6 行） | 修原生崩溃（7.1）：预算 1024 下 18/18 不崩 |
| F2（12-16，`MSTAR_F2=1`） | `engine.lease_before_measure` + `micro_scheduler._measure_rows/_measure_unstarted`：TP leader 先租前缀再量长度（+17 行） | F1 之后分块请求在 TP2 下仍 0 命中；F2 让块从命中之后切起（7.1） |
| 档位配置（12-16） | `configs/qwen3omni_mstar_thinker_tp2_bigstep_{finebk,fine2,enc2}.yaml` | 量 CUDA 图档位补齐与编码器放置的代价（6.9、6.7 ms2） |

v1 的 C1 / C2 试过（逐项叠加 d），本场景没有收益（不预热慢 11–17 ms，预热持平），不进 v2。生成：`python scripts/patches/v2/make_mstar_v2.py --upto M4`。

### vLLM-Omni 补丁 V2（BAGEL 一个提示放多张图）

上游不能一次看 2 帧，原因两处：上限写死 1 张；聊天模板让几张图的 token 连成一段，位置计算把整段合成一个位置（几张图共用一个位置）。V2（14 行）：上限可配（`VLLM_OMNI_BAGEL_MAX_IMAGES`，默认 1），按每张图的起点断开位置。见 `patches/v2/README.md`、`results/g6-v2/NOTES.md`。

### vLLM-Omni 补丁 V3（`/v1/video/chat/stream` 中途换指令）

上游 `session.config` 只在开头收一次，中途再发报 `Unknown type`。V3（15 行，`video_stream_base.py`）：`session.update {"system_prompt"}` 换指令，清掉旧指令下的问答历史，帧保留，按新指令预热已缓冲的帧。与 V2 合在 `patches/v2/vllm-omni-v0.34.0-v2.patch`。

### vLLM-Omni 补丁 V4 / V5（12-16，同接口对比用）

- V4（`video_stream_base.py`）：`session.config` 加 `prewarm`（默认 true）、`consume_frames`（默认 false：回答后清空帧缓冲）、`history_messages`（默认 2）。上游滑动缓冲回答后不清空，预热时的帧位置和回答时错开一位，预热的帧 KV 用不上；`consume_frames` 修掉这一点。
- V5（`realtime/connection.py`，+64 行）：`session.update` 的扩展字段 `prewarm`（图像条目到达时用 `max_tokens=1` 预热当前会话）、`single_render`（`truncation: disabled` 时跳过为算长度的第一遍渲染）。上游按 `extra="ignore"` 解析会话事件，扩展字段会被丢掉，所以从原始 JSON 里读。
- vLLM 的 5880 fused-MoE 表：`configs/vllm_tuned/`（来自另一仓库，`VLLM_TUNED_CONFIG_FOLDER` 加载；vLLM 0.34.0 wheel 里没有 5880 的表）。

## 5. 方法

- 客户端 `bench/instr_once.py`：`--mode msess`（M\* C7）、`rt`、`vws`（vLLM-Omni），对照 `chat-sys`（聊天接口，指令每次重发、只带新帧）。`rt` 显式设 `truncation=disabled`：默认自动截断在 80% 预算触发，xlong 会丢掉唯一图像；超过真实模型上限时则报错，不静默丢帧。
- 负载：640x480 JPEG，2 fps，每秒换一种颜色（每次回答的两帧颜色不同），答“最新一帧的颜色”；20 s，约 20 次回答；max_tokens 8，temperature 0。指令 short / long / xlong（约 20 / 805 / 3136 token，`bench/monitor_texts.py` 任务 A）。
- 发帧节奏（`bench/instr_once.py`，2026-12-16 补写）：客户端时钟从 0 起，第 i 帧在 i × 0.5 s（`--fps 2`）造出；每 `per_turn / fps` = 1 s 回答一次，回答时刻 1.0、2.0 … 20.0 s（`--start 1 --end 20`）。
  - 聊天接口（chat-sys / chat-tail）：帧在客户端等到整秒，和指令一起作为一次请求发出（第一次带 f0–f2，之后每次 2 帧）；不是每 0.5 s 发一帧。
  - realtime / 视频流：每帧在它的到达时刻（i × 0.5 s）单独发出（`conversation.item.create` / `video.frame`）；整秒时刻那一帧发出后紧跟触发消息（`response.create` / `video.query`）。所以每次回答的 2 帧里，较早一帧提前 0.5 s 到服务端，较新一帧与触发同时到。第一次回答 realtime 带 f0–f2，视频流缓冲只留 f1 f2。
  - M\* C7：每帧到达即发；服务端攒够 2 帧自动回答，凑满的那一帧就是触发（第一次是 f0 f1，在 0.5 s；之后 1.5、2.5 … s）。
  - 客户端串行：等这一次回答结束（max_tokens 8，约 0.2 s）才继续按时刻发下一帧；晚于计划时刻 50 ms 记 `late`。Qwen3-Omni 几乎没有（M\* C7 每 180 次约 2 次，都在冷启动的第一次回答之后）；BAGEL 有：vLLM-Omni BAGEL 2 帧视频流 179/200 次晚（回答超过 0.5 s），其余 BAGEL 做法 5–10%（2026-12-16 统计全部 G6 记录）。
  - 因此“预热”最多提前算较早那一帧；较新那一帧总在关键路径上。
- 每格 3 个会话。所有记录 `gpu_foreign_procs` 为空才算数。
- 机器：RTX 5880 Ada（48 GB）。Qwen3-Omni：vLLM-Omni Thinker TP2（2 卡），M\* 3 卡（视觉编码器与 Thinker TP2 rank 0 同卡；第 3 卡放 Talker / Code2Wav，本场景只出文本，不用）。BAGEL：M\* 1 卡，vLLM-Omni 2 卡（阶段 0 与 DiT 各一张）。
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
| 6.5 | 中途换指令（第 8 节） | `scripts/run_g6_v2_switch_cuda.sh` | `results/g6-v2-switch/5880` |
| 6.5x | 中途换指令：B70 XPU BAGEL（M\*、vLLM-Omni） | `scripts/run_g6_v2_switch_xpu.sh` | `results/g6-v2-switch/B70` |
| 6.6 | Qwen3-Omni 首 token 拆分（7.4）：M\* `--log-stats`，vLLM-Omni 用 shim 计时（`step` 记录） | `scripts/run_g6_v2_breakdown_cuda.sh`；`scripts/probes/g6_breakdown_{mstar,vo}.py` | `results/g6-v2-breakdown/5880` |
| 6.7 | 同接口对比（7.5）：视频流统一口径（取走帧、无历史）± 预热、realtime ± 预热（vLLM-Omni 单遍渲染）、聊天；vLLM-Omni 原生两接口与 MoE 表版；M\* C7 与编码器放第 3 卡（ms2） | `scripts/run_g6_v2_unified_cuda.sh` | `results/g6-v2-unified/5880` |
| 6.8 | 原生崩溃修复（7.1）：上游配置 + F1、+ F1 + F2 | `scripts/run_g6_crash_probe_cuda.sh`（`EXP=g6-crash-fix` / `g6-crash-fix2`） | `results/g6-crash-fix`、`results/g6-crash-fix2` |
| 6.9 | 单步 prefill 与 CUDA 图档位（7.3、7.6）：M\* 上游档位（pow2）/ 过细档位（finebk）/ 加 5 档（fine2）/ 编码器放第 3 卡（enc2）/ 第 3 卡 + 加档（enc2fine）；vLLM-Omni 无表 / 加表 | `scripts/run_g6_step_cost_buckets_cuda.sh`、`scripts/run_g6_step_cost_vllm_tuned_cuda.sh` | `results/g6-step-cost-buckets/5880` |
| 6.10 | 多路：3 路同时跑（xlong，7.6）；M\* 编码器同卡 / 第 3 卡，vLLM-Omni 原生；视频流 + 预热、realtime + 预热、聊天 | `scripts/run_g6_v2_multi_cuda.sh` | `results/g6-v2-multi/5880` |
| 6.x | nsys 抓核函数（作废：本机 nsys 2022.4 读不了当前驱动的跟踪） | `scripts/run_g6_v2_nsys_cuda.sh` | `results/g6-v2-nsys/README.md` |

## 7. 三件事（Q5）

数字与来源见 `results/g6-v2/NOTES.md`。

### 7.1 原生 M\* 崩溃的触发条件

方法：同一批会话（聊天接口与 C7，长 / 很长指令）在不同服务配置上跑，每个会话后查服务是否活着（`scripts/run_g6_crash_probe_cuda.sh`）；再临时给 KV 管理器加日志（`results/g6-diag/kv-diag.diff`，已还原）看两卡的租约与提交顺序。

结论：Thinker 每步预算 1024，指令 + 帧超过 1024 token 时分步 prefill；rank 0 在第 1 步还没提交时又为后一步发出前缀租约，rank 1 已按没有租约存了 1024 token，`adopt_cached_prefix` 判定两卡不一致、退出。默认 5/5 崩，预算 16384 0/18，关投机调度 0/4。v2 用预算 16384 避开（指令 + 2 帧一步算完）。

12-16 修复（6.8，同一份上游配置 `configs/qwen3omni_mstar_thinker_tp2.yaml`，研究的其他补丁关，每格 3 会话）：
- 准确机制：TP2 下非 leader 的 `resolve_cached_prefix` 只认租约，而租约在 `decide_cached_prefix`（发这一步时）才拿，晚于量行长度（`input_sequence_len` / `unserved_len`）。所以分块的行量到 0 命中、块从 0 切，第 1 块放弃命中（`_prepare_chunk`）；第 2 块时 rank 0 还没提交第 1 块（异步预取），又租一次 → follower 判定分叉。
- F1（`decide_cached_prefix` 只在 walk 的第 1 块租）：18/18 不崩、0 次 diverged；但分块行仍 0 命中（准入日志 “matched 0 of its 29 pages”），xlong 485 ms。
- F1 + F2（`MSTAR_F2=1`：leader 在量长度之前先租）：18/18 不崩、0 次 diverged，“matched 24 of its 29 pages”；稳态 xlong 聊天 246、C7 245、C7+预热 222 ms；long 241 / 240 / 219。
- 对照预算 16384（同配置）：xlong 296 / 294 / 248，long 289 / 287 / 240。即上游默认预算 + F1 + F2 在单路时比放大预算更快（推测每步 ≤1024 token 落在捕获档位内，未单独验证）。放大预算的另一代价是多路时大 prefill 挡住别人的 decode（未测）。

### 7.2 vLLM-Omni `/v1/realtime` 比聊天接口慢约 50 ms

方法：临时计时（`results/g6-diag/rt-trace.diff`，已还原），并用一个开关跳过 token 长度探测，三种做法交替各 3 个会话。

结论：`_handle_response_create` 每次先 `_truncate_prompt_items`（把整段会话渲染成提示算长度）再 `_build_full_prompt`（再渲染一遍），各约 30 ms。跳过探测 212 → 180 ms（聊天 158）。剩下约 22 ms 未拆。

### 7.3 M\* 预热慢的 26–37 ms

方法：不带缓存的单步 prefill（`bench/step_cost.py`，文本 60–600 词、1–2 张图，max_tokens 1）两框架对比；-O2 编译；单层 MoE 计时（`scripts/probes/moe_prefill_bench.py`）；在本机扫 moe_gemm 表（`scripts/run_g6_kernel_sweep_cuda.sh`）。

结论：上游没有 RTX 5880 的 fused MoE 表，用默认分块；单层 300 token 1.31 → 0.82 ms（vLLM 0.89）。场景里只加表：预热 −23–25 ms；v2 全部补丁后与 vLLM-Omni 基本持平。-O2 无变化。单步仍慢 15–36 ms。12-16 更正：“注意力核也无表”不对——M\* 启动日志里缺表的是编码器的 `ragged_attention`（视觉 16×72、音频 20×64）和 `moe_decode`，Thinker 的注意力不查表。单步慢的主要来源是 CUDA 图档位按 2 的幂补齐（6.9）：1330 token 的一步补到 2048 回放，比不捕获直接算慢约 30 ms；314 token 补到 512 时捕获仍比 eager 快约 10 ms。另：此前所有对比里 vLLM-Omni 也没有 5880 的 fused-MoE 表。

### 7.4 预热后 M\* 为什么不比 vLLM-Omni 快（12-16）

问题：预热在 vLLM-Omni 上省约 32 ms、M\* 上省约 41 ms（xlong，同口径），预热后两者却持平。

方法：6.6，每格 2 个会话，去掉第一次回答取中位数；看每次回答的前缀命中 / 新算 token 与各段耗时。

结论（xlong，ms）：
- M\* C7 不预热：预处理 31 + 编码 46 + Thinker 93 + 其余 14 = 184（命中 3072，新算 696）；预热：22 + 34 + 66 + 17 = 139（命中 3456，新算 312，第 1 帧 KV 保留）。
- vLLM-Omni：聊天 68 + 36 + 70 = 173；视频流 49 + 19 + 70 = 137（命中 3136，新算 643：缓冲满只丢最老一帧、回答后不清空，预热时的帧位置与回答时错开一位，前缀对不上，2 帧都重算；预热只省旧帧编码和解码。12-16 更正：问答历史在一轮之内不变，不是原因，6.7 里“取走帧 + 2 条历史”与“取走帧 + 无历史”同为约 120 ms）；realtime 124 + 36 + 70 = 230。
- M\* 新算 token 只有一半，但两头抵掉：编码器与 Thinker rank 0 同卡，1 帧 1200 patch 按档位补到 2048 回放（34 vs 19 ms）；Thinker 一步 312 token 补到 512；两个 walk 之间与前后约 13 ms。（12-16 更正：上一版写“编码器未编译”“每步固定开销 40–45 ms”，前者不对——1 帧那一档捕获了，2 帧那一档 eager；后者是两点外推，已由 6.9 的实测替代。）
- 不预热时和同框架聊天接口比，M\* 慢 7–20 ms；原“M\* 快 31–43 ms”是和 realtime 比。
- 详细报告：`report/v2/deep/g6_deep_dive.html`。

### 7.5 同接口对比（12-16，6.7）

做法：两边都补到能走同一个接口（M\* C8：`/v1/video/chat/stream` 与 `/v1/realtime?duplex=0`；vLLM-Omni V4：视频流回答后取走帧；V5：realtime 预热与单遍渲染）。xlong 指令、单路，每格 3 会话约 60 次回答，全部答对；M\* 3 卡、vLLM-Omni 2 卡。稳态首 token 中位数（ms）：

| 接口 | M\* 不预热 / 预热 | vLLM-Omni 不预热 / 预热 |
|---|---|---|
| 视频流（统一口径） | 190 / 146 | 155 / 121 |
| realtime（vLLM-Omni 单遍渲染） | 187 / 145 | 192 / 149 |
| 聊天 | 185 | 173 |

- 对照：M\* C7 189 / 147；vLLM-Omni 原生视频流 135、原生 realtime 220。
- vLLM-Omni 加 5880 MoE 表（`configs/vllm_tuned`）：视频流 + 预热 115、realtime + 预热 138、聊天 158，不预热 realtime 174；比无表快 2–18 ms（多数 2–6）。
- M\* 编码器放第 3 卡（ms2）：视频流 196 / 142、realtime 198 / 141、C7 198 / 139、聊天 196；单路不预热慢 6–11 ms、预热后快 4–8 ms。
- 结论：realtime 上两边打平；视频流上 vLLM-Omni 快约 25 ms；两边预热都省 34–44 ms（只能省较早那一帧）。

### 7.6 图形式的价值与每次回答的固定开销（12-16，6.9、6.10）

- CUDA 图档位（单步 prefill 中位数 ms，20 次；文本 314 / 688 / 1330 / 2597 token，图 1 / 2 张）：M\* pow2 74.5 / 97.4 / 147.5 / 178.6 / 126.9 / 244.9；fine2 65.6 / 86.2 / 119.5 / 178.8 / 129.7 / 236.1；enc2fine 65.4 / 85.0 / 146.5 / 182.2 / 125.2 / 233.4；finebk（档位太多、rank 0 显存不够，几乎全 eager）84.4 / 92.6 / 117.8 / 177.6 / 132.6 / 241.3；vLLM-Omni 无表 52.8 / 69.0 / 98.9 / 171.1 / 108.0 / 156.2，加表 51.3 / 67.7 / 95.2 / 165.3 / 98.4 / 145.7。加档位能省 9–28 ms，但还剩与 vLLM-Omni 的差距（vLLM-Omni prefill 不捕获，没有补齐）。
- walk 计时（`--log-stats`，xlong + 预热）：编码器前向 30.6 + 其他 3.4；Thinker 前向 62.5 + 3.1；两个 walk 之间 13.2 ms。nsys 作废（6.x）。
- 能跳的 walk 已跳（语音分区、指令、较早帧）；“新帧 → 编码 → Thinker prefill → 首 token”是关键路径，不可跳。前端渲染指令只占约 5 ms（xlong + 预热 22 对 short + 预热 17）。改为“一个会话一个长请求、帧流式追加”（M\* 全双工 realtime 已有的 `live_result_stream`）推算单路省 5–10 ms，未实现。
- 多路（3 路同时、xlong，每格 180 次回答全对，ms）：编码器同卡 视频流 + 预热 268、realtime + 预热 264、聊天 345；编码器放第 3 卡 185 / 202 / 269；vLLM-Omni 227 / 243 / 345。同一行配置单路几乎无效、3 路时每次回答快 62–83 ms，并比 vLLM-Omni 快 41–76 ms。机制推测（未做核函数级验证）：编码器单独一张卡后，一路编码时另一路 Thinker 可同时算。
- 编码器注意力 `ragged_attention` 扫表（`results/g6-ragged-sweep`）：视觉 head_dim 72 在 sm_89 无可用候选（FlashInfer JIT 编译失败、cuDNN THD 需 Hopper），音频得 1 行 cuDNN。

## 8. 中途换指令（Q6）

数字与来源见 `results/g6-v2-switch/NOTES.md`。

| 接口 | 上游 | v2 |
|---|---|---|
| M\* C7 | 再发 `session.config` 能换，但清空已到未答的帧 | `session.update {"instructions"}`：只换指令，帧保留；开 `prewarm` 时立即发一个 max_tokens=1 的预热：[新指令 + 待答帧，没有则上一轮回答过的最后一帧] |
| vLLM-Omni `/v1/realtime` | 原生：`session.update` 改 `instructions` | 不改 |
| vLLM-Omni `/v1/video/chat/stream` | 不能 | 补丁 V3 |
| 聊天接口 | 客户端换文本即可（对照） | |

预热为什么带一帧：BAGEL 的“只有图”的轮按无角色格式渲染（`_render_bare`），只有指令的请求按角色轮渲染，两者 token 不同，单独预热指令命中不了之后的回答。带一帧时提示结构与正式回答相同，新指令那段 KV 能被下一次回答复用；那一帧的 KV 用不上。

方法：第一次给指令 A，第 7 次回答前只发 B（不重发帧），第 14 次前换回 A。A 报颜色，B 报冷暖（warm / cool / neutral，`bench/monitor_texts.py` 任务 B），从答案能看出新指令是否立即生效（“跟随”，与判得对不对分开）。`--nonce`：指令前加会话名，B 不会命中别的会话留下的缓存。汇总 `python -m bench.switch_summary`。

结论（M\* BAGEL，1 卡，每秒 1 帧、每帧回答一次）：
- 只发新指令就立即生效：换后第一次回答全部按新指令的格式答。
- 不预热时，换上没见过的新指令那次回答要整段 prefill 新指令：长指令多约 80 ms，很长指令多约 450 ms（约 800 vs 356 ms）；换回用过的 A 不多花时间（A 的 KV 还在前缀缓存里）。
- 换指令时预热：长指令的代价完全藏掉（336 ms，与稳态相同）；很长指令 801 → 563 ms。剩下约 200 ms 是下一帧在等预热算完：预热要约 830 ms，而从换指令到下一帧只有约 640 ms（客户端时间戳推算）；前缀命中数证明预热之后那次回答命中了整段新指令。
- B70 XPU 复测：6 种 BAGEL 接口的切换首答全部跟随新指令（108/108）。完整 TTFT 与正确率见 `results/g6-v2-switch/B70/NOTES.md`；其中 vLLM-Omni realtime 与聊天对照在 xlong 切回 A 后仍分别为 676 / 658 ms，高于稳态 369 / 338 ms，原因尚未单独追踪。
- Qwen3-Omni（5880，TP2，每秒 2 帧、每次回答 2 帧）补测：两框架 18 格换后首答全部跟随新指令（108/108）。不预热时换上新的 xlong 指令首答多 140–155 ms（M\* 318 vs 178；vLLM-Omni realtime 385 vs 229；聊天 303 / 321 vs 180 / 170），long 多约 35–55 ms；M\* 开预热后 xlong 134 ms，等于稳态；vLLM-Omni 视频流（V3）126 vs 140，也藏掉。换回 A 与稳态相同。
- vLLM-Omni BAGEL（5880，2 卡，每帧回答一次）补测：9 格换后首答全部跟随（54/54）。换上新的 xlong 指令首答多约 540–550 ms（realtime 992 vs 443，聊天 941 vs 400），视频流（V3）735 vs 402，只藏掉一部分。原先的解释“换指令时缓冲无帧”不对：服务端日志显示换指令后新指令预热立即开始，但离下一次提问只有 212–519 ms，预热 prefill 约 880 ms；提问在发出 358–682 ms 后才被引擎接收，之后命中 3200 token（`results/g6-v2-switch/5880/vllm-omni-bagel/server/shim.log`）。
- 5880 上换回 A 不多花时间（vLLM-Omni 视频流 xlong 多约 60 ms 除外）；B70 上 realtime / 聊天的切回 A 变慢在 5880 没有重现。
- 数据：`results/g6-v2-switch/5880`（`NOTES.md`）；补测前 12-07 起的 NVIDIA 驱动错配已随重启消失。

## 9. 复现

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
scripts/run_g6_v2_switch_cuda.sh           # 8 中途换指令（PHASES 选段；BMS_DIR / MODES_BMS 选 M* BAGEL 的目录与接口）
scripts/run_g6_v2_switch_xpu.sh            # 8 中途换指令 B70 XPU 复测（仅 BAGEL：bms、bvo）
python scripts/patches/v2/make_mstar_v2.py # 补丁
scripts/summarize_g6_v2.sh && envs/mstar/bin/python report/v2/figs/g6v2_figs.py && bash report/v2/build.sh   # 汇报
```
