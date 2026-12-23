# G6 第五轮：vLLM-Omni realtime 改动（2026-12-21）

目标：vLLM-Omni 的 realtime（`/v1/realtime`，半双工）与视频流（`/v1/video/chat/stream`）在同一服务上首 token 差 35 ms，
差在会话层（进引擎之前），把它改到与视频流一致；改完重测单路、多路，并查清 3 路同时到达时 M* 中位数低的原因。

补丁：`patches/g6final/vllm-omni-v0.34.0-final6.patch`（取代 final.patch）。干净代码备份：`connection_V6_clean.py`、`video_stream_base_clean.py`。
服务状态：`STATE=vo-final6`（2 卡，GPU 4、5，调优 MoE 表，`--disable-websocket-compression`）。

## 改了什么

| # | 改动 | 开关 | 原来的问题 |
|---|---|---|---|
| ① | 关 WebSocket 压缩（上游已有参数） | `--disable-websocket-compression` | uvicorn 默认 permessage-deflate；realtime 每个图像条目回送两份整图，单压一份约 3.7 ms；M\* 的 axum WebSocket 不压缩 |
| ② | 图像条目到达即在线程里解码成 PIL（uuid = 原始字节 md5），预热改为解码完才开始、一次一个、回答在等时不开始、取消时仍提交再中止（与视频流相同） | `decode_on_arrival` | 回答时才 base64 解码、过处理器；预热用另一份处理缓存（skip_mm_cache），回答时 2 张图都要重做 |
| ③ | 回送 `conversation.item.added/done` 不带图 | `slim_echo` | 每个图像条目回送两份整图 |
| ④ | 会话大小按条目缓存 | `size_cache` | 每插一条都把整段会话（含 base64 图）序列化一遍量大小（上限 64 MB），2 张图时约 3–4 ms，一次回答两次 |

②③④ 是 `session.update` 扩展字段（从原始 JSON 读，上游解析会丢未知字段），默认关 = 上游。会话大小两种算法逐字节相同（240890 = 240890）。

## 各项贡献（单路、很长指令、2 卡，每臂 3 会话 × 19 次 = 57 次，全部答对）

数据：`results/g6-rt6-diag/5880/vo-final6-comp`、`vo-final6-nocomp`（带临时计时代码，`diag-full.diff`），`scripts/probes/g6_vo_iface2.py` → `iface2.json`。

| 臂 | 压缩开 | 压缩关 |
|---|---|---|
| 视频流 + 预热 | 131.7 | 127.5 |
| realtime + 预热（只有第一版补丁） | 166.7 | 152.7 |
| + ② 到达即解码 | — | 142.3 |
| + ③④（= 最终） | 135.2 | 132.0 |
| 最终、不预热 | — | 183.5 |

贡献：① −14 ms（视频流 −4）；② −10；③④ −10。与视频流的差 35 → 4.5 ms。调度 → 首 token 各臂都约 80 ms，新算 token 都约 317：省下的全在进引擎之前。
逐段（改前 → 改后）：发出 → 会话层读到 20.4 → 6.1；渲染 43.1 → 28.1；交给引擎 9.6 → 1.9（其中 response.created 等事件 8.7 → 1.1）；进调度 12.8 → 9.1。
剩余约 4.5 ms：图像条目解析、回送约 5 ms（`item_rx->echoed` 5.0），交给引擎 1.9 对 0.3 ms。要再省需把条目处理移到单独的接收任务（未做）。

## 正式数据（不带计时代码）

- 单路：`results/g6-rt6/5880/vo-final6/records.jsonl`（short / long / xlong × 5 臂 × 3 会话 × 20 次）。
- 多路：`results/g6-rt6-phase/5880/vo-final6`（1 / 3 错开 / 2、3、4、6 同步；视频流 + 预热、realtime + 预热）；M\* realtime 多路 `ms-final-enc0-r4`、`ms-final-r4`。
- 汇总：`python3 -m bench.phase_multi_summary results/g6-rt6-phase/5880 --json ...`；报告 `report/final/g6_deep_dive.html` 第 7、8、11 节。

## 3 路同时到达：差在哪（已验证）

带计时代码的多路（`results/g6-rt6-multidiag/5880/vo-final6`，每臂 32 组，`scripts/probes/g6_multi_diag.py` → `multidiag.json`），
3 路同步、视频流 + 预热，按到达先后、相对第一次发送的中位（ms）：

| | 第 1 个 | 第 2 个 | 第 3 个 |
|---|---|---|---|
| 会话层读到 | 2.6 | 5.6 | 8.3 |
| 交给引擎 | 35.9 | 46.0 | 55.0 |
| 调度器第一次看到 | 45.7 | 122.4 | 122.7 |
| 首 token | 127 | 248 | 248 |

第 1 个请求进调度后单独算一步（约 76 ms）；第 2、3 个交给引擎时这一步已开始，同步调度下要等它结束才被看到，然后在同一步里一起算（约 126 ms）。
视觉编码调用：覆盖 1 个请求 32 次、覆盖 2 个请求 64 次；错开到达时全部只覆盖 1 个。realtime 同样（3 路同步 139 / 260 / 260）。
原因：按步算。第 1 个请求的那一步已开始，正在算的一步不能加请求，第 2、3 个（晚到不到 10 ms）只能等下一步，再被并成一批，两个都在这批算完时才出第一个字。与同步 / 异步调度无关（下方 A/B）。注意：日志里“async scheduling being disabled”那条警告只要用自定义调度器类就会打，两种配置都有，不能当证据；看调度器类名（`OmniARScheduler` 同步 / `OmniARAsyncScheduler` 异步，`stage_config.py:377` 选）。

M\* 2 卡（`results/g6-phase-multi-stats/5880/ms-final-enc0-r4/stats_rank.json`）：进调度 → 首块 104 / 165 / 219 ms（单路 89），Thinker prefill 每个约 52 ms、批 1，视觉编码约 21 ms、批 1，
`thinker_mixed`（一个 prefill + 一个 decode）约 51 ms。M\* 一个接一个放行，相邻约 55 ms，所以第 2 个比 vLLM-Omni 的第 2 个早出约 50 ms，第 3 个与 vLLM-Omni 差不多。

## 异步调度 A/B

`configs/qwen3omni_vllm_omni_thinker_async.yaml`（只改 `async_scheduling: true`；服务日志确认是 `OmniARAsyncScheduler`），`scripts/chain_g6_rt6_async.sh` → `results/g6-rt6-async/5880/vo-final6-async`。
每格 3 会话，全部答对。首 token 中位（ms），括号为按到达先后：

| | 关（vo-final6） | 开（vo-final6-async） |
|---|---|---|
| 视频流 + 预热 1 路 | 123 | 121 |
| 视频流 + 预热 3 路同步 | 238（131 / 242 / 242） | 240（128 / 243 / 245） |
| 视频流 + 预热 3 路错开 | 117 | 116 |
| realtime + 预热 1 路 | 125 | 131 |
| realtime + 预热 3 路同步 | 247（140 / 252 / 249） | 248（140 / 251 / 252） |
| realtime + 预热 3 路错开 | 122 | 122 |

结论：异步调度不改变多路同时到达的结果，“关了异步调度”这一假设被否定。异步调度只把下一步的调度提前到本步执行期间；正在算的一步仍不能加入新请求。
未测的方向：不把同时到达的几个 prefill 并成一批（例如限制每步 prefill token 数），让 vLLM-Omni 也一个接一个出。

## 让 vLLM-Omni 也一个接一个出：限制每步 token 数（2026-12-21，已测，无效）

只改部署配置的 `max_num_batched_tokens` 32768 → 384 / 512（`configs/qwen3omni_vllm_omni_thinker_b384.yaml`、`_b512.yaml`），
另测并发上限 `max_num_seqs` 4 → 8（`_s8_b32768.yaml`、`_s8_b384.yaml`）。全部 2 卡、很长指令、每格 3 会话，全部答对。
脚本：`scripts/chain_g6_b384_multi.sh`、`chain_g6_b384_single.sh`、`chain_g6_s8.sh`；每步编码覆盖几个请求：`scripts/probes/g6_step_pack.py`（读 shim count 的 mm_encoder 行）。
数据：`results/g6-rt6-b384`、`g6-rt6-b512`、`g6-rt6-s8`、`g6-rt6-b384-single`（失败的并行尝试移到 `results/_failed_2312`：两条多路链服务名相同互相停掉，已把 `run_g6_phase_multi_cuda.sh` 的服务名改为按 TAG）。

视频流 + 预热，中位（按到达先后）ms：

| | 默认（并发 4，每步 32768） | 每步 ≤384 | 每步 ≤512 | 并发 8，每步 32768 | 并发 8，每步 ≤384 | M* 2 卡 |
|---|---|---|---|---|---|---|
| 1 路 | 123 | 122 | 124 | 126 | 127 | 114 |
| 3 路同步 | 238（131/242/242） | 231（127/233/284） | 238（131/241/286） | 238（128/246/246） | 235（131/238/287） | 194（138/194/247） |
| 4 路同步 | 289（128/293/292/292） | 277（128/238/321/363） | — | 286（131/287/292/290） | 271（135/238/325/374） | 247（139/…/295） |
| 6 路同步 | 304（134/…/389/411） | 372（147/…/540） | 365（137/…/495） | 374（135/376×5） | 378（147/…/542） | 325（157/…/377） |

单路代价（每步 ≤384）：预热后 +1–8 ms；不预热、聊天（约 640 token 分两步）+42–58 ms。

结论：
- 拆不干净：第 2 个用掉约 312 token 后剩下的预算分给第 3 个，第 3 个的图只要有一个 token 进了这一步就整张编码——3 路同步时仍有一半编码步覆盖 2 个请求。
- 拆干净了也慢：4 路时相邻约 80–110 ms（M* 约 55–60 ms）。vLLM-Omni 一步里视觉编码和 Thinker prefill 先后做，每步还有与 token 数无关的固定开销（MoE 读权重约 30 ms），并批时分摊、拆开后每个请求各付一次。
- 推断：M* 相邻 55–60 ms < 编码 21 + prefill 52 ms，说明下一个请求的编码与当前请求的 Thinker prefill 有重叠（编码器是单独的节点）。
- 最慢的那个两边几乎相同（3 / 4 / 6 路：M* 2 卡 247 / 295 / 377，vLLM-Omni 242 / 292 / 377[并发 8]）：总计算量相同，差在出的顺序。
- 并发上限 8：6 路变成“先 1 个、其余 5 个一起”，中位 304 → 374，最慢 411 → 377。
- vLLM-Omni 保持默认。
