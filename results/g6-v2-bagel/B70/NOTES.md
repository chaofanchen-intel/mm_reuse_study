# BAGEL v2：B70 XPU（2026-12-02）

## 状态

M* 的完整矩阵已完成；vLLM-Omni 阶段尚未运行。复测时 XPU 0、1 分别占用 28.9 GiB、26.1 GiB，不能安全启动需要两张卡的 Omni 配置；运行器会等待空闲卡，不绕过占用检查。XPU 2 用于 M*，所有记录的 `gpu_foreign_procs` 均为空。

这不是完整的 M* vs vLLM-Omni 同场景结论。`mstar_xpu` 中既有 I2T 1/64-token 数字不是流式“指令只发一次”场景，不在此处混用。

## 环境与复现

- 主机：edgeaihost15，Intel Arc Pro B70 ×3；本轮 M* 用 XPU 2。
- M*：干净 base `d9fd26d792844a2034362cf8afc2cb967c727ab4`，完整 v2 补丁；Python 模块与 C7 Rust server 均来自 `external/mstar-v2`。Rust release build 成功。
- vLLM-Omni：B70 配置为两阶段、两卡；本轮因 XPU 0、1 忙碌而未启动。
- M* 运行：`PHASES=mstar scripts/run_g6_v2_bagel_xpu.sh`；每项 3 会话，short / long / xlong，各会话 21 个回答（两帧项 20 个）。
- 原始记录：`mstar/records.jsonl`；服务清单与日志：`mstar/server/`；base 和补丁校验：`mstar/tree.txt`。

## M* 稳态结果

单位为 ms；稳态为每会话第一个回答之后的 TTFT 中位数。短指令约 20 token，long 约 805 token，xlong 约 3136 token。

| 做法 | 每轮帧数 | short | long | xlong | 正确率 |
|---|---:|---:|---:|---:|---|
| `chat-sys`（指令每次重发） | 1 | 383 | 399 | 414 | 63/63，各长度 |
| C7 `/v1/video/stream` | 1 | 373 | 402 | 414 | 63/63，各长度 |
| C7 `/v1/video/stream` | 2 | 670 | 683 | 722 | 60/60，各长度 |
| C7 + 逐帧预热 | 2 | 425 | 458 | 465 | 60/60，各长度 |

单帧 C7 与 `chat-sys` 的 TTFT 基本持平；指令较长时两者均有前缀命中（long 约 768 token/请求，xlong 约 3136 token/请求），短指令不足一个缓存块。两帧/轮的预热相对不预热降低稳态 TTFT 约 33%–37%。冷启动首回答单独列在汇总数据中，不并入稳态中位数。

## Omni 待完成

两张卡空闲后运行：

```bash
PHASES=vo scripts/run_g6_v2_bagel_xpu.sh
```

这会测量 `rt`、`vws` 和 `chat-sys`，沿用一帧/回答、每格 3 会话的负载。完成后再将 Omni 稳态 TTFT 和正确率补入比较表。