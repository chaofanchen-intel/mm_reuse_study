# G6 中途换指令：Intel Arc Pro B70 XPU

日期：2026-12-07。原始记录：`mstar-bagel/records.jsonl`、`vllm-omni-bagel/records.jsonl`；可机读汇总：`summary.json`。

## 方法

- 设备：Intel Arc Pro B70 XPU ×3；M* BAGEL 单卡，vLLM-Omni BAGEL 两卡。正式运行期间 XPU 0 保持忙碌，实验只使用连续空闲检查通过的 XPU 1/2；记录中 54 个会话均无外部 GPU 进程标记。
- 版本：M* v0.3.0（`d9fd26d7`）+ v2 补丁/C7；vLLM-Omni v0.34.0 + BAGEL V2、视频流 V3。C7 与 V3 的 `session.update` 在本次运行前已加入现有 external worktree；Rust release 构建、Omni Python 语法检查均通过。
- 每个会话 21 次回答；1 帧/秒、每帧回答一次；第 7 次回答前切到 B，第 14 次前切回 A；`--nonce` 令每个会话的指令文本唯一。短 / 长 / 很长指令，每个接口和指令组合各 3 个会话。
- 首 token 中位数：稳态排除首次回答和两次切换后的首答；`to_new` 是切到 B 后首答，`back` 是切回 A 后首答。稳态每格 n=54，`to_new` / `back` 各 n=3。正确率不等同于切换跟随率：跟随按首词是否属于当前任务要求的颜色词或冷暖词判定。

## 结果

首 token 中位数，单位 ms；每格格式为“稳态 / 切到 B 后第 1 次 / 切回 A 后第 1 次”。

| 框架 / 接口 | 指令 | 稳态 / B / A | 跟随新指令 | 全部答对 |
|---|---|---:|---:|---:|
| M* C7 `msess` | short | 387 / 386 / 393 | 6/6 | 56/60 |
| M* C7 `msess` | long | 396 / 443 / 402 | 6/6 | 60/60 |
| M* C7 `msess` | xlong | 427 / 838 / 427 | 6/6 | 60/60 |
| M* C7 `msess+W` | short | 384 / 390 / 379 | 6/6 | 56/60 |
| M* C7 `msess+W` | long | 403 / 396 / 404 | 6/6 | 60/60 |
| M* C7 `msess+W` | xlong | 424 / 777 / 424 | 6/6 | 60/60 |
| M* chat `chat-sys` | short | 366 / 356 / 377 | 6/6 | 58/60 |
| M* chat `chat-sys` | long | 401 / 446 / 400 | 6/6 | 60/60 |
| M* chat `chat-sys` | xlong | 425 / 837 / 426 | 6/6 | 60/60 |
| vLLM-Omni `rt` | short | 334 / 326 / 336 | 6/6 | 59/60 |
| vLLM-Omni `rt` | long | 349 / 411 / 431 | 6/6 | 60/60 |
| vLLM-Omni `rt` | xlong | 369 / 679 / 676 | 6/6 | 60/60 |
| vLLM-Omni `vws` | short | 306 / 309 / 304 | 6/6 | 51/60 |
| vLLM-Omni `vws` | long | 315 / 311 / 312 | 6/6 | 52/60 |
| vLLM-Omni `vws` | xlong | 338 / 491 / 482 | 6/6 | 58/60 |
| vLLM-Omni chat `chat-sys` | short | 307 / 305 / 308 | 6/6 | 56/60 |
| vLLM-Omni chat `chat-sys` | long | 315 / 365 / 400 | 6/6 | 60/60 |
| vLLM-Omni chat `chat-sys` | xlong | 338 / 645 / 658 | 6/6 | 60/60 |

## 观察

- 18 个“接口 × 指令”格子中，切换后的首答全部跟随新指令（108/108）；任务判定正确率为 51/60–60/60。无请求错误，所有会话均完成 21 次回答，且 `gpu_foreign_procs` 为空。
- 新指令的长文本 prefill 会抬高首答时延。xlong 下 M* C7 为 838 ms（稳态 427 ms）；换指令时预热降至 777 ms。vLLM-Omni realtime 为 679 ms（稳态 369 ms），视频流为 491 ms（稳态 338 ms）。
- 切回 A 的时延并非所有接口都回到稳态。M* C7 xlong 回到 427 ms；vLLM-Omni realtime 与聊天对照分别为 676 ms、658 ms（稳态分别为 369 ms、338 ms），该差异在三个会话中都出现。视频流回到 482 ms（稳态 338 ms）。这是观测结果，缓存保留/淘汰原因尚未单独验证。
- 正确率低于满分的格子主要出现在短指令和 vLLM-Omni 视频流；格式跟随仍为 6/6，不能把任务判错解释成没有切换指令。

复现：`WAIT_HOURS=2 scripts/run_g6_v2_switch_xpu.sh`。此 runner 只支持 BAGEL 的 `bms`、`bvo` phase；默认结果目录为 `results/g6-v2-switch/B70/`。