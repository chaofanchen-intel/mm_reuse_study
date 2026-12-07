# v2 场景六 + 中途换指令（5880，2026-12-07）

场景：第一次给指令 A 和帧，之后只推帧；第 7 次回答前只发新指令 B（不重发帧），第 14 次前换回 A。
A 报最新一帧的颜色，B 报冷暖（warm / cool / neutral），答案能看出换指令是否立即生效。
`--nonce`：指令前加会话名，换上的 B 不会命中别的会话留下的缓存；换回 A 时同一会话前面的 A 可能还在前缀缓存里。

脚本 `scripts/run_g6_v2_switch_cuda.sh`；汇总 `python -m bench.switch_summary results/g6-v2-switch/5880/*/records.jsonl`（`5880/summary.json`）。

## 各接口能否中途换指令（读代码）

| 接口 | 上游 | 本研究 |
|---|---|---|
| M\* C7 `/v1/video/stream` | 再发 `session.config` 能换，但清空已到未答的帧 | C7 新增 `session.update`：只换指令，帧保留；开预热且有待答帧时立即按新指令预热 |
| vLLM-Omni `/v1/realtime` | 原生：`session.update` 改 `instructions`，会话里的帧保留 | 不改 |
| vLLM-Omni `/v1/video/chat/stream` | 不能：`session.config` 只在开头收一次，中途发报 `Unknown type` | 补丁 V3（15 行）：`session.update` 换 `system_prompt`，清掉旧指令下的问答历史，帧保留，按新指令预热 |
| 聊天接口 | 客户端每次带指令，换文本即可（对照） | |

## 机器状态：只跑成了 M\* BAGEL

12-07 起本机 NVIDIA 用户态驱动是 580.196.07、内核模块仍是 580.178.04，NVML 初始化失败（`Driver/library version mismatch`）。
- NCCL 2.28 初始化必须调 NVML：2 卡最小 all_reduce 也失败 → Qwen3-Omni（两框架都是 TP2）起不来（`run-qms-nccl-fail.log`）。
- vLLM 靠 NVML 识别 CUDA 平台：识别不出 → `NotImplementedError`（`get_omni_ar_worker_cls`）→ vLLM-Omni 单卡也起不来（`vllm-omni-bagel/server-failed-*`）。
- M\* 单卡（BAGEL）正常。需要管理员重载 nvidia 内核模块或重启；之后 `PHASES="qms qvo bvo" scripts/run_g6_v2_switch_cuda.sh`。
- 期间挑卡 / 启动检查改用 CUDA 读显存（`scripts/probes/cuda_used_mib.py`），记录里 `gpu_foreign_procs` 为 None（查不了，不等于没有）。

## 结果：M\* BAGEL（1 卡，每秒 1 帧、每帧回答一次；每格 3 个会话，每会话 2 次换指令）

首 token 中位数 ms：

| 接口 | 指令 | 稳态 | 换到新指令后第 1 次 | 换回 A 后第 1 次 | 换后第 1 次跟随新指令 | 换后第 1 次答对 | 全部答对 |
|---|---|---|---|---|---|---|---|
| C7 `session.update` | short | 332 | 320 | 346 | 6/6 | 4/6 | 57/60 |
| C7 `session.update` | long | 342 | 416 | 335 | 6/6 | 6/6 | 60/60 |
| C7 `session.update` | xlong | 360 | 818 | 369 | 6/6 | 6/6 | 60/60 |
| 聊天接口（换文本） | short | 329 | 335 | 328 | 6/6 | 6/6 | 58/60 |
| 聊天接口（换文本） | long | 343 | 405 | 337 | 6/6 | 6/6 | 60/60 |
| 聊天接口（换文本） | xlong | 369 | 810 | 344 | 6/6 | 6/6 | 60/60 |

- 换指令立即生效：换后第一次回答全部按新指令的格式答（12/12 跟随）。答错的是 BAGEL 自己的冷暖判断（把紫色说成 warm、黑色说成 cool），不是没换上。
- 换上没见过的新指令，第一次回答要把新指令整段 prefill：长指令（约 800 token）多约 70 ms，很长指令（约 3100 token）多约 450 ms。之后回到稳态。
- 换回用过的 A 不多花时间（与稳态相同）：A 的 KV 还在前缀缓存里。
- C7 与聊天接口一样：每帧回答一次时没有“攒帧”的空档，逐帧预热用不上。（下一节：换指令时预热。）

## 换指令时预热（M\* C7，`mstar-bagel-w/`，同一服务里 msess 与 msess+W 交替，每格 3 个会话）

C7 收到 `session.update` 且开了 `prewarm` 时，立即发一个 max_tokens=1 的请求：[新指令 + 待答帧，没有则上一轮回答过的最后一帧]。
带一帧是为了提示结构与正式回答相同（BAGEL 只有图的轮按无角色格式渲染，只有指令的请求按角色轮渲染，token 不同）。

| 接口 | 指令 | 稳态 | 换到新指令后第 1 次 | 换回 A 后第 1 次 | 换后第 1 次跟随 | 全部答对 |
|---|---|---|---|---|---|---|
| C7 不预热 | short | 331 | 327 | 316 | 6/6 | 60/60 |
| C7 不预热 | long | 336 | 419 | 328 | 6/6 | 60/60 |
| C7 不预热 | xlong | 356 | 801 | 339 | 6/6 | 60/60 |
| C7 换指令时预热 | short | 327 | 326 | 333 | 6/6 | 57/60 |
| C7 换指令时预热 | long | 337 | **336** | 336 | 6/6 | 60/60 |
| C7 换指令时预热 | xlong | 358 | **563** | 364 | 6/6 | 60/60 |

- 长指令：换指令的代价完全藏掉（419 → 336，等于稳态）。
- 很长指令：801 → 563。剩下约 200 ms 是下一帧在等预热：预热约 820–860 ms（= 换指令到新帧的空档 + 多出的首 token，客户端时间戳推算，3 个会话），空档只有约 640 ms（每秒 1 帧、回答约 360 ms）。
- 不是没命中：xlong 每个会话的前缀命中，不预热 59136 token / 21 请求，预热 65408 / 23 请求；多出的 6272 ≈ 换上 B 那次回答从只命中 768 变成 3072，加上换回 A 那次预热命中 A 的 3072。
- 推论（未测）：换指令离下一帧超过约 830 ms 时能全部藏掉；帧更密时藏得更少。
- 汇总：`python -m bench.switch_summary results/g6-v2-switch/5880/mstar-bagel-w/records.jsonl`。

## B70 XPU 复测

详细配置、结果表与记录校验见 [`B70/NOTES.md`](B70/NOTES.md)。正式矩阵由 `scripts/run_g6_v2_switch_xpu.sh` 运行，仅覆盖 BAGEL 的 M\* 与 vLLM-Omni 接口；Qwen3-Omni 不在本次范围内。
