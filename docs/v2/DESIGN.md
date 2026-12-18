# 多模态复用实验 v2：指令只给一次，之后只推帧（第三轮，2026-12-17）

本文件只写第三轮：**每个框架只有两种状态——原生、最终版**，全部数据在 2026-12-17 重新测过。
第一、二轮的做法、编号（C7、C8、M1–M4、K1、F1、F2、V2–V5、“M\* v2”）和数字已归档到 `docs/v2/DESIGN_round1-2.md`，本文正文不再用这些编号；对照表在 `patches/g6final/README.md` 末尾。
详细报告：`report/v2/deep/g6_deep_dive.html`（`python report/v2/deep/build.py` 生成）。

## 1. 场景

1. 第一次请求：指令 + 开头的帧。
2. 之后客户端**不再发任何文本**，只推帧（每秒 2 帧，帧到就发），每秒问一次“最新一帧是什么颜色”。
3. 每次回答沿用第一次的指令；只算上次回答之后新到的帧。
4. 客户端不重发“指令 + 全部帧”。指令只在服务端存一份，指令的 KV 由服务端的前缀缓存复用。
5. 中途可以换指令：客户端只发一条新指令（不带帧），之后照旧只推帧。

模型 Qwen3-Omni（只出文字）。机器 RTX 5880 Ada 48 GB。M\* v0.3.0（`d9fd26d7`），vLLM-Omni v0.34.0（`06a28821`）。

## 2. 要回答的问题

| # | 问题 |
|---|---|
| Q1 | 两边原生能不能做这个场景，用哪个接口？ |
| Q2 | 最终版相对原生改了什么，各改动值多少？ |
| Q3 | 同一接口、同一客户端下，最终版 M\* 与最终版 vLLM-Omni 的首 token 时延和正确率；M\* 的优势在哪里，没有优势的地方原因是什么？ |
| Q4 | 单次回答的时间花在哪里（nsys 核函数时间线）？ |
| Q5 | 中途换指令能否只发新指令就生效、代价多大？ |
| Q6 | 原生 M\* 打开前缀缓存后为什么会崩，修好没有？ |

## 3. 两种状态

### 3.1 原生（上游原样）

| | M\* 原生 | vLLM-Omni 原生 |
|---|---|---|
| 能用的接口 | 只有聊天接口（每次重发指令 + 新帧）；`/v1/realtime` 只收音频，没有视频会话接口 | `/v1/video/chat/stream`（帧到就解码，回答时带缓冲里的 2 帧，缓冲回答后不清空）、`/v1/realtime`（每帧一条图像条目，`response.create` 触发）、聊天接口 |
| 部署 | 上游 `qwen3omni_thinker_tp2.yaml`：3 卡，视觉编码器与 Thinker rank 0 同卡，第 3 卡放 Talker / Code2Wav；TP2 下前缀缓存默认关；CUDA 图档位只有 2 的幂 | Thinker TP2，2 卡 |
| 5880 上要的最小改动 | `MSTAR_SPEECH_NODES_EAGER=1`（Talker 的 Triton 核超共享内存，不开启动失败）；Thinker KV 池 1024 页（上游 2048 页每卡 12 GiB，rank 0 还放编码器，启动预热时 OOM，2026-12-17 三次复现） | 无 |
| MoE 分块表 | 上游没有 5880 的表，用默认分块 | vLLM 0.34.0 没有 5880 的表 |
| 配置文件 | `configs/g6final/mstar_native.yaml`；打开前缀缓存的对照 `mstar_native_prefix.yaml` | — |

### 3.2 最终版（相对原生的全部改动）

M\*（补丁 `patches/g6final/mstar-v0.3.0-final.patch`，配置 `configs/g6final/mstar_final.yaml`）：

| 改动 | 作用 |
|---|---|
| 视频流 `/v1/video/chat/stream`（与 vLLM-Omni 同协议）、半双工 `/v1/realtime?duplex=0`，都可预热 | 能做本场景，并能和 vLLM-Omni 用同一个客户端比 |
| 帧到达就处理：预热（较早那一帧到达时算 [指令 + 该帧]）+ 编码器输出按内容缓存 + 处理过的图像文件按内容记住 + 前缀缓存 | 回答时较早那一帧不再解码、处理、编码、prefill |
| 相邻图合成一次编码；图像预处理缓存；指令分词缓存（第三轮） | 减少前端与编码的次数 |
| TP2 分块 prefill 的前缀缓存修复（`MSTAR_F1` 默认开、`MSTAR_F2=1`） | 打开前缀缓存后不崩，且分块请求也能命中（第 7 节） |
| 编码器放第 3 卡；CUDA 图档位在本场景的步长附近加档 | 少补齐；rank 0 显存够捕获；多路时编码与 Thinker 并行 |
| 5880 的 MoE 分块表（`configs/kernel_tables`，`MSTAR_KERNEL_TABLES`） | MoE prefill 快约 40% |
| 编码器输出缓存的存储改为预先分配的锁页内存 + 异步拷贝（第三轮） | 存储不再占关键路径（单次约 5 ms → 0.2 ms；端到端在噪声内） |

vLLM-Omni（补丁 `patches/g6final/vllm-omni-v0.34.0-final.patch`，`configs/vllm_tuned`）：

| 改动 | 作用 |
|---|---|
| 视频流：`consume_frames`（回答后取走帧，预热的 KV 能命中）、`prewarm`、`history_messages`；`session.update` 中途换指令 | 与 M\* 同口径；原生缓冲错开一位，预热只省较早帧的解码、处理，省不到它的 KV |
| realtime：`prewarm`、`single_render`（关截断时只渲染一遍提示） | 原生每次回答渲染两遍，各约 30 ms |
| 5880 的 MoE 表（`VLLM_TUNED_CONFIG_FOLDER`） | 快 2–18 ms |

试过、不进最终版：FlashInfer allreduce（不支持 sm_89）；torch 对称内存 one-shot allreduce（单测只快约 10%，nsys 显示图回放里仍是 NCCL）；vLLM-Omni 编码器单独一张卡（阶段配置拒绝 `mm_encoder_tp_mode`，连接器是 D2H2D）。

## 4. 方法

- 客户端 `bench/instr_once.py`。接口：`vws`（视频流）、`rt`（realtime）、`chat-sys`（聊天，对照）；`+W` = 预热。统一口径 `--vws-knobs --consume --history 0`（回答后取走帧、不带问答历史）。
- 发帧节奏（第三轮起）：第 i 帧在 i × 0.5 s 发出；**第一次提问在 0.5 s（第 2 帧 f1 到达时）**，之后每秒一次，到 19.5 s，共 20 次，每次正好 2 帧（f0 f1、f2 f3 …）。第一、二轮从 1.0 s 开始，第一次带 3 帧（视频流缓冲只留 2 帧），已改（`--start` 默认 0.5）。
- realtime / 视频流：每帧在到达时刻单独发；第 2k+1 帧发出后紧跟触发。较早的一帧提前 0.5 s 到服务端，**较新那一帧与提问同时到，任何一边都不可能提前处理它**——预热最多省较早那一帧。
- 负载：640x480 JPEG，每秒换一种颜色；max_tokens 8，temperature 0。指令 short / long / xlong（约 20 / 805 / 3136 token）。
- 每格 2 个会话（40 次回答）；每台服务先跑一个 4 s 的聊天会话热身（不计）。首 token 取中位数，去掉每个会话第一次回答（稳态）。所有记录 `gpu_foreign_procs` 为空才算数。
- 卡数：M\* 3 卡（Thinker TP2 + 编码器一张），vLLM-Omni 2 卡（Thinker TP2，编码器在 rank 0 上）。TP2 放在同一 NUMA 的一对卡上（0/1、2/3、4/5、6/7）。
- nsys：本机 2022.4 版读不了当前驱动的跟踪；改用 2026.6.1（`scripts/env_cuda.sh` 设 `NSYS`），`--cuda-graph-trace=node` 能看到图里每个核。分析脚本 `scripts/probes/nsys_{turns,phases,window}.py`：按客户端时间戳对齐每次回答，切成 前端（提问到第一个 GPU 核）/ 编码 / 交接 / Thinker 四段。

## 5. 实验

| 编号 | 内容 | 脚本 | 结果目录 |
|---|---|---|---|
| E1 | 单路：M\* 原生、M\* 原生 + 前缀缓存、M\* 最终；vLLM-Omni 原生、最终。3 种指令 × 各接口 ± 预热 | `scripts/run_g6_final_cuda.sh`（`STATE=…`） | `results/g6-final/5880/<状态>` |
| E2 | 3 路同时（xlong）：M\* 最终、M\* 最终但编码器与 Thinker 同卡、vLLM-Omni 最终 | `scripts/run_g6_final_multi_cuda.sh` | `results/g6-final-multi/5880` |
| E3 | 中途换指令（第 7、14 次回答前换） | `scripts/run_g6_final_switch_cuda.sh` | `results/g6-final-switch/5880` |
| E4 | nsys 单次回答时间线（xlong，视频流 ± 预热） | `scripts/run_g6_nsys_cuda.sh` | `results/g6-nsys/5880`、`results/g6-nsys-final/5880` |
| E5 | 小改动 A/B（allreduce、同步 / 异步存编码输出） | `scripts/run_g6_final_cuda.sh`（`STATE=ms-final-nccl / ms-final-syncenc`，`EXP=g6-ab`） | `results/g6-ab/5880` |

批量顺序：`scripts/chains/chain{A,B,C}.sh`（每组卡一条链，串行）。

## 6. 结果

数字以报告为准（报告直接读结果目录生成）。要点：

稳态首 token 中位数（ms），很长指令；M\* 3 卡、vLLM-Omni 2 卡；全部答对。

| | M\* 原生 | M\* 最终 | vLLM-Omni 原生 | vLLM-Omni 最终 |
|---|---|---|---|---|
| 视频流 + 预热 | 无接口 | 124 | 134（自带预热） | 119 |
| 视频流 不预热 | 无接口 | 164 | — | 165 |
| realtime + 预热 | 无接口 | 123 | 无预热 | 160 |
| realtime 不预热 | 无接口 | 163 | 230 | 192 |
| 聊天 | 598（无前缀缓存） | 166 | 176 | 169 |
| 3 路同时：视频流 + 预热 / realtime + 预热 / 聊天 | — | 158 / 156 / 226 | — | 198 / 236 / 329 |

- 短 / 长指令时视频流 + 预热 vLLM-Omni 快 18–21 ms（M\* 130 / 132，vLLM-Omni 109 / 114）；M\* 很长指令反而更快，原因未查。
- 时间构成：首 token ≈ 固定部分 + 每帧部分。M\* 固定约 84、每帧约 40 ms（vLLM-Omni 73 / 46）。预热只能挪走较早那帧。固定部分中 MoE 约 30 ms 是显存带宽下限：48 层 × 128 专家 × 3 × 2048 × 768 ≈ 29B 参数，TP2 每卡 29 GB，960 GB/s → 30 ms；nsys 实测 31–32 ms（预热）、36 ms（不预热，token 翻倍）。
- nsys（预热，很长指令，`results/g6-nsys-final/5880/phases.json`）：提问 → GPU 开始 M\* 35 / vLLM-Omni 51 ms；编码完 → 首 token M\* 72 / vLLM-Omni 57 ms；首 token 126 / 129。M\* 多出来的是编码器 → Thinker 的节点交接（GPU 空闲 12–17 ms，两次采集间与 Thinker allreduce 里等另一张卡的时间此消彼长）。
- vLLM-Omni 视频流 vs realtime（预热，很长指令，会话层临时计时，38 次回答中位数，`results/g6-vo-iface*/5880/vo-final/iface.json`，计时代码 `diag-full.diff`，已还原）：引擎内“调度 → 首 token”两边都约 81 ms（同样新算约 312–317 token，编码器缓存都命中）；差别在进引擎之前：触发送到会话层 6 vs 20 ms（realtime 每个图像条目把整图回送两遍 item.added + item.done，逐条处理，单条约 16 ms，`g6-vo-iface-rtitem`），渲染提示 31 vs 37，交给引擎前 0.4 vs 8.6，进调度 9 vs 13（推断：realtime 的 base64 图到这里才解码）。关 WebSocket 压缩（`--disable-websocket-compression`）后触发延迟 2 vs 11 ms，首 token 122 vs 154，仍差 32 ms。计时这一轮视频流波动（渲染提示 31 / 21 ms 两轮），首 token 133 比正式 119 慢。M\* realtime 回送只带 id，故与视频流一样（123 / 124）。
- 单次无缓存 prefill（`results/g6-final-stepcost/5880/*.jsonl`，每格 20 次中位数，ms）：文本约 300 / 680 / 1330 / 2580 token：M\* 原生 90 / 115 / 190 / 299，M\* 最终 64 / 86 / 143 / 245，vLLM-Omni 原生 54 / 70 / 100 / 175，最终 54 / 69 / 100 / 174；1 图 / 2 图：M\* 原生 153 / 294，最终 126 / 169，vLLM-Omni 108 / 155、110 / 157。vLLM-Omni 原生日志 “Using default MoE config”，最终版读 `configs/vllm_tuned/`，但单路 prefill 无差别。
- 3 路时编码器放第 3 卡比同卡快 27–59 ms；编码器同卡的 M\* 也比 vLLM-Omni 快 13–55 ms。
- 换指令（很长新指令）：所有格子换后第一次都按新指令答（6/6）。不预热时 M\* 多 258 ms、vLLM-Omni 多 153–160 ms（推断：M\* 每步 1024 token 要分 4 步，vLLM-Omni 每步 32768）；预热时两边都藏掉。
- 原生 + 前缀缓存：短指令 0/3 出错；长、很长 3/3（第一次请求即 `TP ranks diverged`）。
- 小改动 A/B（`results/g6-ab`）：异步存编码输出、one-shot allreduce 端到端都在 ±5 ms 波动内；最终版用 NCCL。one-shot 没效果的原因：`OneShotAllReduce` 在 torch.compile 的前向里退回 NCCL，而 Thinker 是编译的。

### 6.1 第四轮（2026-12-18）：M\* 的 allreduce 与交接

补丁 `patches/g6final/mstar-v0.3.0-round4.patch`（打在最终版补丁之后），A/B 脚本 `scripts/run_g6_handoff_ab_cuda.sh`，结果 `results/g6-handoff/5880/`。同一组卡（0、1、6）依次跑，第一组同日重测最终版作基线；每格 3 会话 × 19 次回答，全部答对。

- A1：Thinker TP allreduce 用 FlashInfer 0.7.2 的 PCIe IPC 实现（`tp_allreduce: pcie_ipc`），经自定义算子进 torch.compile 和 CUDA 图。微基准 320 token 110 → 70 µs（`results/g6-ar-bench`）；nsys 里 Thinker 段 allreduce 17.6 → 8.8 ms（vLLM-Omni 8.2）。
- A2：分组图像行的 MRoPE 位置在主机上一次算好（`MSTAR_A2=1`），去掉每张图的 `.item()` 同步和十几个小核函数；与原实现逐位相同。
- 视频流 + 预热短 / 长 / 很长：基线 134 / 134 / 121 → A1 126 / 128 / 122 → A1+A2 125 / 123 / 118 ms；vLLM-Omni 最终 109 / 114 / 119。
- 编码器与 Thinker rank 0 同卡（只用 2 张卡计算，`configs/g6final/mstar_final_enc0.yaml`）单路反而更快：122 / 123 / 126（同日 3 卡 134 / 134 / 121）。推断：编码输出不经共享内存交给 rank 0；rank 0 显存紧，1024 token 与 batch 32 的部分档位捕获不下。再加 A1+A2（`configs/g6final/mstar_final_enc0_pcie.yaml`，`ms-final-enc0-a1a2`）：视频流 + 预热 122 / 124 / 116，realtime + 预热 122 / 122 / 114，聊天 150 / 154 / 160；卡数对等下除视频流 + 预热短、长指令（差 13 / 10 ms）外，各格都比 vLLM-Omni 快。3 路未测。
- 短指令 nsys（`results/g6-nsys-short`）：vLLM-Omni 前端 51 → 37 ms（每次渲染的指令短），与 M\* 的 36 持平，M\* 很长指令下前端的优势消失；剩下的差在交接（GPU 空闲 12–15 ms：编码器收尾 3、Thinker 收消息与调度约 5、admit / plan 3、preprocess 1 ms）。
- 3 路摄像头用第四轮代码重测（12-18，GPU 0、1、6，M* 与 vLLM-Omni 同日，很长指令，每格 171 次回答全部答对）：视频流 + 预热 / realtime + 预热 / 聊天，M* 2 卡 176 / 164 / 269，M* 3 卡 135 / 158 / 234，vLLM-Omni 2 卡 230 / 256 / 313 ms。第三轮代码（12-17）为 M* 2 卡 185 / 215 / 274、3 卡 158 / 156 / 226，vLLM-Omni 198 / 236 / 329；vLLM-Omni 同一配置两天差 32 ms（视频流 + 预热），3 路对主机负载敏感，名次不变。脚本 `STATE=ms-final-enc0-r4 / ms-final-r4 NCAM=3 scripts/run_g6_final_multi_cuda.sh`；vLLM-Omni 的 12-17 记录改名为 `old-1217-records-c*.jsonl`（脚本追加写入，同目录混了两次）。
- 微基准的坑：FlashInfer 的 JIT 要 CUDA 13 的 nvcc（`scripts/env_cuda_mstar.sh` 的 `CUDA_HOME`）；系统 `/usr/bin/nvcc` 12.0 不认 `--compress-mode`。

## 7. 原生 M\* 打开前缀缓存后崩溃

机制（代码依据见报告第 9 节）：Thinker 每步预算 1024，指令 + 帧超过 1024 token 时分块 prefill。TP2 下非 leader 只认 leader 的前缀租约，而租约在发这一步时才拿，晚于量行长度；第 2 块时 rank 0 还没提交第 1 块（异步预取）又租一次，rank 1 判定两卡不一致（`TP ranks diverged`）退出。
修复：一个 walk 的前缀只在第 1 块决定（`MSTAR_F1`，默认开）；leader 先租前缀再量长度（`MSTAR_F2=1`），分块请求也能命中。

## 8. 中途换指令

各接口都只发新指令：M\* 视频流 / realtime 与 vLLM-Omni realtime 原生支持 `session.update`；vLLM-Omni 视频流原生不能，最终版补上。从答案格式判断新指令是否立即生效（A 报颜色，B 报冷暖）。`--nonce` 防止命中别的会话的缓存。结果见报告第 8 节。

## 9. 复现

```bash
git -C external/mstar worktree add --detach ../mstar-v2 d9fd26d7
git -C external/mstar-v2 apply ../../patches/g6final/mstar-v0.3.0-final.patch
(cd external/mstar-v2/rust/server && cargo build --release)
git -C external/vllm-omni apply ../../patches/g6final/vllm-omni-v0.34.0-final.patch
STATE=ms-native ALLOWED_GPUS=0,1,6 scripts/run_g6_final_cuda.sh      # E1，其余 STATE 同理
NCAM=3 STATE=ms-final ALLOWED_GPUS=0,1,6 scripts/run_g6_final_multi_cuda.sh   # E2（第四轮：STATE=ms-final-r4 或 ms-final-enc0-r4）
STATE=ms-final scripts/run_g6_final_switch_cuda.sh                    # E3
PHASES=ms-final scripts/run_g6_nsys_cuda.sh                           # E4
python scripts/probes/nsys_turns.py … && python scripts/probes/nsys_phases.py …
python report/v2/deep/build.py
```
