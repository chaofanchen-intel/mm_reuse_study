# BAGEL v2：B70 XPU（M* 2026-12-02；Omni 2026-12-07 更新）

## 状态

M* 与 vLLM-Omni 的同场景矩阵均已完成。M* 使用 XPU 2；Omni 使用 XPU 1、2。所有纳入比较的会话 `gpu_foreign_procs` 均为空，且无请求错误。`mstar_xpu` 中既有 I2T 1/64-token 数字不是流式“指令只发一次”场景，不在此处混用。

Omni 初次运行的 `rt/xlong` 结果作废：默认 realtime 自动截断在 80% 预算时触发。B70 配置 `max_model_len=6144`、`max_tokens=8`，触发阈值为 4908 token；含图 xlong prompt 约 4969 token，自动截断删除唯一帧，留下约 3154 token 的纯文本提示，模型于是持续回答 “black”（8/63 正确，稳态 TTFT 114 ms）。客户端现已为 `rt` 显式设置 `truncation=disabled`；超过真实模型长度会报错，不会静默丢帧。修正后 xlong 为 63/63 正确，稳态 TTFT 360 ms。初次原始记录保留在原目录，修正组单独存放，汇总时不要把两组 `rt/xlong` 合并。

## 环境与复现

- 主机：edgeaihost15，Intel Arc Pro B70 ×3；本轮 M* 用 XPU 2。
- M*：干净 base `d9fd26d792844a2034362cf8afc2cb967c727ab4`，完整 v2 补丁；Python 模块与 C7 Rust server 均来自 `external/mstar-v2`。Rust release build 成功。
- vLLM-Omni：B70 两阶段、两卡；本轮使用 XPU 1、2。
- M* 运行：`PHASES=mstar scripts/run_g6_v2_bagel_xpu.sh`；每项 3 会话，short / long / xlong，各会话 21 个回答（两帧项 20 个）。
- Omni 初次运行：`PHASES=vo scripts/run_g6_v2_bagel_xpu.sh`；原始记录 `vllm-omni/records.jsonl`。除 `rt/xlong` 外的结果有效。
- 修正后的 realtime xlong：`EXP=g6-v2-bagel-rt-no-trunc PHASES=vo INSTRS=xlong SESSIONS=3 END=20 MODES_VO=rt WAIT_HOURS=0 scripts/run_g6_v2_bagel_xpu.sh`；记录在 `../../g6-v2-bagel-rt-no-trunc/B70/vllm-omni/records.jsonl`。
- M* 原始记录：`mstar/records.jsonl`；服务清单与日志：`mstar/server/`；base 和补丁校验：`mstar/tree.txt`。

## M* 稳态结果

单位为 ms；稳态为每会话第一个回答之后的 TTFT 中位数。短指令约 20 token，long 约 805 token，xlong 约 3136 token。

| 做法 | 每轮帧数 | short | long | xlong | 正确率 |
|---|---:|---:|---:|---:|---|
| `chat-sys`（指令每次重发） | 1 | 383 | 399 | 414 | 63/63，各长度 |
| C7 `/v1/video/stream` | 1 | 373 | 402 | 414 | 63/63，各长度 |
| C7 `/v1/video/stream` | 2 | 670 | 683 | 722 | 60/60，各长度 |
| C7 + 逐帧预热 | 2 | 425 | 458 | 465 | 60/60，各长度 |

单帧 C7 与 `chat-sys` 的 TTFT 基本持平；指令较长时两者均有前缀命中（long 约 768 token/请求，xlong 约 3136 token/请求），短指令不足一个缓存块。两帧/轮的预热相对不预热降低稳态 TTFT 约 33%–37%。冷启动首回答单独列在汇总数据中，不并入稳态中位数。

## 同场景稳态对比

每格 TTFT 为 ms 中位数 / 正确数；稳态排除每会话第一个回答。主比较均为一帧一答，每项 3 会话、每会话 21 个回答。

| 框架 / 做法 | short | long | xlong |
|---|---:|---:|---:|
| M* `chat-sys` | 383 / 63/63 | 399 / 63/63 | 414 / 63/63 |
| M* C7 `/v1/video/stream` | 373 / 63/63 | 402 / 63/63 | 414 / 63/63 |
| vLLM-Omni `chat-sys` | 306 / 63/63 | 315 / 63/63 | 342 / 63/63 |
| vLLM-Omni `/v1/realtime`（截断关闭） | 337 / 63/63 | 350 / 63/63 | 360 / 63/63 |
| vLLM-Omni `/v1/video/chat/stream` | 303 / 63/63 | 316 / 61/63 | 331 / 61/63 |

短指令下 prefix 不足一个缓存块；long / xlong 的 C7 与聊天接口每请求命中约 768 / 3136 token。Omni `rt` 修正组的 xlong 每请求命中约 3136 token。`vws` 的 long、xlong 各有 2 次颜色误判（61/63）；其余主比较格为 100%。

M* 两帧一答补充结果：C7 不预热 short / long / xlong 稳态 TTFT 为 670 / 683 / 722 ms；逐帧预热为 425 / 458 / 465 ms，正确率均为 60/60。预热降低约 33%–37%。