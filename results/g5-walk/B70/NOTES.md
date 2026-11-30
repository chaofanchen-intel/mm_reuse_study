# G5：BAGEL 每个 walk 的固定开销——XPU 图能省多少，剩下的花在哪里（B70，2026-11-30）

G4（`results/g4-bagel-upload/B70/NOTES.md`）的结论是 M\* M1 之后与 vLLM-Omni 的差距"主要来自每个 walk 的固定开销（约 50 ms，eager）"。本实验回答两个问题：

1. 打开 XPU 图后，这部分开销能省多少？
2. 剩下的时间花在哪里？

场景、客户端与参数都与 G4 相同（`bench/upload.py`；Q/W 两臂；512 与 980；每格 8 个会话、3 问；temperature 0，max_tokens 16）。M\* 都开 M1（ViT 输出缓存 1024 MB），单卡（xpu-smi 卡 1），v0.3.0 + 本研究补丁（新增 `09-G`，见 `patches/README.md`）。

| 目录 | 配置 | 用途 |
|---|---|---|
| `mstar/eager` | `bagel_mstar_xpu_i2t.yaml`（eager） | 同日基线（干净计时） |
| `mstar/graph` | `bagel_mstar_xpu_i2t_graph.yaml`，batch 1，prefill 桶 128 | 干净计时 |
| `mstar/graph32` | 同上，prefill 桶 32 与 128 | 干净计时 |
| `mstar/{eager,graph}-diag` | 同 eager / graph，另开 `MSTAR_PHASE_TIMING=20` 与 `MSTAR_FWD_LOG` | 拆分：worker 各阶段、LLM 每步的发射时间与 GPU 尾部 |
| `mstar/{eager,graph}-stats` | 同 eager / graph，另开 `--log-stats`（每格 4 个会话） | 拆分：请求从接收到首个输出块的时间线（`request_stats.log`） |

脚本：`scripts/run_g5_walk_xpu.sh`（前四个目录）、`scripts/run_g5_stats_xpu.sh`（stats 与 graph32）。汇总：`python3 -m bench.request_stats_summary <request_stats.log>`。诊断目录的 TTFT 含同步开销，只用来拆分时间，不与干净目录比较。

## 有效性

- 干净目录（eager、graph、graph32）全部回答正确（96/96）。所有服务都只用卡 1（卡 0 被其他任务占用，未使用）。
- 同日 eager 基线与 G4 的 M1 结果一致：重复提问 512 时 99.8 对 97.2 ms，980 时 198.9 对 198.3 ms。
- 单卡开图：batch 1 时捕获 4 个 decode 图，另有 1 个（graph）或 2 个（graph32）prefill_text 图，全部成功。默认的捕获集合在 32 GiB 卡上资源不足，这是 G4 关图的原因。

## 结果（TTFT 中位数 ms；"重复提问"= Q 第 2、3 问与 W 各问，前缀命中，ViT 缓存命中）

| 分辨率 | 请求 | M\* eager | M\* 图（桶 128） | M\* 图（桶 32+128） | vLLM-Omni（G4） |
|---|---|---|---|---|---|
| 512 | 重复提问 | 99.8 | 86.4 | **77.0**（−23%） | 64.6 |
| 512 | 冷请求（Q 第 1 问） | 368.0 | 348.3 | 329.6（−10%） | 274.4 |
| 980 | 重复提问 | 198.9 | 189.1 | **182.6**（−8%） | 95.2 |
| 980 | 冷请求 | 969.9 | 956.0 | 943.0（−3%） | 871.6 |

节点耗时（`mstar_step_seconds`，每请求合计，重复提问，512）：

| 节点 | eager | 图（桶 128） | 图（桶 32+128） |
|---|---|---|---|
| `LLM:prefill_text`（问题约 16 token） | 57.9 | 43.0 | 35.5 |
| `LLM:decode`（2 步） | 99.0 | 56.9 | 57.0 |

## 拆分一：每个 walk 在 worker 里的时间（`fwd.log`，中位数，每步同步计时）

| walk | eager：发射 / 发射后 GPU 尾部 | 图：回放发射 / GPU 时间 |
|---|---|---|
| decode（1 token） | 46.7 / 0.1 | 0.2 / 26.6 |
| prefill_text（约 16 token） | 52.9 / 0.1 | 0.2 / 43.3（桶 128） |
| prefill_vit（980 图像尾部 55 token，不在图内） | 51.3 / 0.6 | 51.6 / 0.6 |

- **eager 时每个 LLM walk 约 50 ms，几乎全是主机发射内核的时间**：发射结束后 GPU 只再忙 0.1–0.6 ms。不论 walk 处理 1 个、16 个还是 55 个 token，耗时都约 50 ms。这就是 G4 所说的"每个 walk 约 50 ms 的固定开销"。
- **开图后发射降到 0.2 ms，walk 时间变为 GPU 时间**。decode 26.6 ms 接近带宽下限：每步读约 14 GB 权重，608 GB/s 时约 23 ms。prefill_text 用 128 桶时，约 16 个 token 被补到 128，GPU 要 43 ms。加 32 桶后节点耗时降到 35.5 ms。
- worker 主循环每次迭代的 CPU 时间为 2.5–2.6 ms（`iter_total.cpu`，eager 与图相同），不是瓶颈。偶发的 gen2 垃圾回收要 27–60 ms，全程 4–9 次，会落在个别请求上。

## 拆分二：请求时间线（`request_stats.log`，图（桶 128），512 重复提问，中位数 ms）

| 段 | 图 | eager |
|---|---|---|
| 接收 → 预处理完成（data worker：解图、分词、键） | 10.7 | 11.3 |
| 预处理完成 → conductor 接收 | 0.6 | 0.6 |
| conductor 接收 → 首个输出块 | 63.0 | 74.3 |
| 其中 `LLM:prefill_text` walk（worker 内 pre + fwd + post） | 42.3 | 54.2 |
| 其中 walk 以外（conductor 派发、输入传输、输出回送与反分词） | 约 21 | 约 20 |

- 980 时"接收 → 预处理完成"为 33.8 ms（512 为 10.7 ms）。重复提问也要重新解码与预处理整张图，因为 BAGEL 没有用 M3b/M4 的文件记忆，这两项目前只接入 Qwen3-Omni。
- 客户端 TTFT 比服务端"接收 → 首个输出块"多约 10 ms，是 HTTP 与前端的时间。

## 结论

1. **"每个 walk 约 50 ms"在 B70 上是 eager 的主机发射开销，开 XPU 图即可去掉。** 解码每步从约 47 ms 降到 27 ms（−43%）。512 重复提问的 TTFT 从 99.8 降到 77.0 ms（−23%），与 vLLM-Omni 的差距从 35 ms 缩小到 12 ms。代价是一个 20 行补丁（09-G）和一份配置，无需改动框架其他部分。
2. **短 prompt 的 prefill 应有小桶。** 上游最小的 prefill 桶是 128 token；只有十几个 token 的问题补到 128 后，GPU 时间比 decode 多 60%。加 32 桶后每个文本 walk 省约 8 ms。
3. **剩下的差距不在 worker 里。**
   - 512：约 21 ms 是 walk 以外的派发与回送，约 11 ms 是 data worker，约 10 ms 是 HTTP。三项合计与 vLLM-Omni 的总开销同量级，剩余 12 ms 的差距主要是 prefill 本身。
   - 980：差距 87 ms，主要有两项。
     - 一是图像尾部多出的 `LLM:prefill_vit` walk，约 52 ms。它不在图里，仍是 eager 的发射时间；起因是 KV 池满时不缓存图像结束处的半页（G4）。
     - 二是 data worker 重复解码与预处理 980 图像，比 512 多约 23 ms。
4. **下一步可做的，按投入从小到大：**
   - 把 BAGEL 接上 M3b/M4 的文件记忆，跳过重复解码，980 预计省约 20 ms。
   - KV 池满时为图像结束处的半页淘汰一整页，去掉尾部 walk，980 省约 50 ms；也可以把 prefill_vit 的短尾部纳入图。
   - walk 以外约 21 ms 的派发与回送，需要在 conductor / worker 层合并 walk 才能去掉。
