# G6 第六轮（2026-12-22）：M* 交接逐段、编码与 Thinker 合成一个节点、walk 的固定开销

全部是第四轮代码（A1 PCIe allreduce + A2 主机算位置），同一组卡（0,1,2）依次跑：`scripts/chain_g6_fuse.sh`。
补丁 `patches/g6final/mstar-v0.3.0-round6.patch`（F3 `MSTAR_FUSE_VISION=1`、F4 `MSTAR_SPLIT_LEAD_TEXT=1`）。

## 变体

| 目录 | 内容 |
|---|---|
| ms-enc0 | 2 卡计算，编码器与 Thinker rank 0 同卡（`mstar_final_enc0_pcie.yaml`），同日基线 |
| ms-fused | F3：`prefill_vision` 只有 Thinker 一个节点，两张 TP 卡各算一份编码（`mstar_fused_pcie.yaml`） |
| ms-split | F4：指令单独一个 `prefill_text` walk，其余同 ms-enc0 |
| ms-nogroup | `MSTAR_GROUP_IMAGES=0`：每帧一对 walk，其余同 ms-enc0 |
| ms-3c | 3 卡，编码器独占第 3 卡（`mstar_final_pcie.yaml`） |

## 单路首 token 中位数（ms，`bench/fuse_summary.py`，每会话去掉第 1 次，54 次回答，全部答对）

| 变体 | vws+W 短 | vws+W 很长 | rt+W 短 | rt+W 很长 | vws 短 | vws 很长 |
|---|---|---|---|---|---|---|
| ms-enc0 | 123.5 | 117.4 | 122.8 | 117.0 | 150.2 | 158.8 |
| ms-fused | 114.4 | 108.7 | 116.0 | 110.2 | 140.6 | 146.4 |
| ms-3c | 129.1 | 119.0 | 127.5 | 118.2 | 155.4 | 156.7 |
| ms-split | 130.4 | 123.2 | 130.1 | 121.5 | 187.8 | 202.3 |
| ms-nogroup | 164.0 | 170.7 | 165.9 | 169.8 | 205.8 | 215.2 |

（报告用 build.py 的 summarize，保留每会话第 1 次，数字差 1–2 ms。）

## 交接逐段（nsys，很长指令视频流 + 预热，28 次回答中位数，`results/g6-nsys-r6/5880/*/handoff-warm.json`）

编码 GPU 算完 → Thinker prefill 在 GPU 上开始：2 卡 14.6 ms，3 卡 18.4 ms，合并节点 1.9 ms。

| 段 | 2 卡 | 3 卡 |
|---|---|---|
| ① 编码 GPU 完 → worker 发现 | 0.0 | 0.0 |
| ② 编码器后处理（登记、拷到锁页内存、路由、发送） | 4.1 | 3.7 |
| ③④ 消息、读入（2 卡时 rank 0 同进程） | 0.1 | 2.3 |
| ⑤ 调度、组批 | 1.8 | 2.7 |
| ⑥ 检查输入 + prepare_inputs（拼行） | 4.4 | 4.9 |
| ⑦ declare / admit / plan / preprocess | 3.7 | 4.4 |
| ⑧ 发射 → GPU | 0.1 | 0.1 |

- 拷贝：编码卡 4 个张量 × 2.46 MB（两帧嵌入 + 3 层 deepstack）D2H，每张 Thinker 卡 H2D 同样大小，DMA 各约 0.4 ms。较早那帧 Thinker 已有缓存，仍然传。
- walk → walk（同一节点，Thinker prefill → decode，decode 已提前 plan）：GPU 空等约 4.9 ms（2 卡）。
- 合并节点：`prepare_inputs` 里 eager 编码，CPU 发射约 1700 个 CUDA API 调用，编码 GPU 26.1 ms（nsys）对捕获版 23.5 ms；编码内核结束后 1.9 ms Thinker 前向开始。不用 nsys 时 conductor 收到 → 第一个输出块 95.8 → 88.1 ms。

## walk 的固定开销

- 空 walk（ms-split 预热后，指令 walk 全部命中、不跑前向）：首 token +6 ms。nsys：编码器 walk 晚开始 8.6 ms = 空 walk 本身 2.0 + 结束到下一个 walk 开始 4.8 + 多一次派发约 1.8。
- ms-split 不预热 +43 ms：前缀按 256 token 的页命中（每次回答命中 3072 = 12 页），指令末尾不满一页的几十个 token 要重算；默认布局里它和新帧在同一次前向里，拆开后单独跑一次 Thinker 前向（约 30 ms，MoE 前向的下限）。walk 统计里 `Thinker/prefill_text` fwd 29.8 ms。
- ms-nogroup +53 ms（预热）：第一对 walk 的 Thinker 也要跑一次约 28 ms 的前向（两次 prefill_vision fwd 合计 82.9 对 55.5 ms），加 walk 与交接的固定开销。

## 多路

chain 第 C 步，`results/g6-fuse-multi/5880/{ms-fused-r4,ms-final-enc0-r4}`；视频流 + 预热、很长指令，每格 3 会话 × 每路 16 次回答。
数字 = 首 token 中位数 / 各路中位数里最大的（ms）。

| | 1 路 | 3 路同时 | 3 路错开 | 4 路同时 | 6 路同时 |
|---|---|---|---|---|---|
| 合并节点·2 卡（12-22） | 109 | 195 / 221 | 107 / 107 | 238 / 262 | 326 / 336 |
| 两个节点·2 卡（12-22 同日重测） | 117 | 195 / 242 | 114 / 114 | 247 / 294 | 322 / 377 |
| 两个节点·3 卡（12-21，g6-phase-multi） | 119 | 180 / 222 | 117 / 117 | 211 / 262 | 260 / 348 |
| vLLM-Omni·2 卡（12-21） | 123 | 238 / 242 | 117 / 119 | 289 / 293 | 304 / 411 |

- 同为 2 卡：中位数持平，最慢的那路早 21–41 ms；错开到达时等于单路（快 7 ms）。
- 3 路同时各路中位数按到达先后：两个节点 130/197/242，合并节点 113/207/221，vLLM-Omni 131/242/242。合并后后两个几乎同时出，像 vLLM-Omni。推断：像素直接进 Thinker 队列，第 1 个在算时第 2、3 个都已排队，可进同一步；两个节点时要等编码器一个一个交结果。没有逐步日志验证。
- 对 3 卡：中位数高 15–66 ms，最慢的那路持平或更早。多路看中位数时编码器独占一卡仍是最好的放法。

## 12-23 报告重构（第 7 轮数据）
- 报告 report/final 改为“最终最优”写法：M* 最终·2 卡 = 合并节点（F3），并列“两节点·2 卡（合并前）”“最终·3 卡”。
- 同日重测（scripts/chain_g6_final7.sh）：A 单路全接口 → results/g6-final7/5880；B 多路 → results/g6-fuse-multi/5880/ms-fused-r4；C 逐请求统计 → results/g6-phase-multi-stats/5880/ms-fused-r4/stats_rank.json；D 换指令 → results/g6-final7-switch/5880。
- 11.1 甘特图：各指标按各自完成先后排序，个别请求会错位；前端段取 max(首 token − 进引擎耗时, 收到→预处理完)。
