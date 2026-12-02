# G6：指令只给一次，之后只推帧（Qwen3-Omni，5880，2026-12-02）

场景（用户确认）：
1. 第一次：指令 + 开头几帧。
2. 之后客户端只推帧，每秒两帧，帧到就发，不再发任何文本。
3. 模型一直按第一次的指令处理。
4. 每次只算新到的帧；上次处理过的帧不再参与，也不重算。
5. 问：指令的缓存能否复用？原生支持还是改代码？哪个接口？

G5 / G5b / G5c 不是这个场景：它们用聊天接口，客户端每秒整包重发“系统提示 + 指令 + 全部帧”（见各自 NOTES 与 deck 场景五的测法说明）。

客户端 `bench/instr_once.py`，汇总 `python -m bench.instr_once_summary ... --json summary.json`，结果 `summary.md` / `summary.json`。脚本 `scripts/run_g6_instr_once_cuda.sh`（vLLM-Omni 全部做法；M\* 聊天接口）、`scripts/run_g6_mstar_session_cuda.sh`（M\* 补丁 C7）。图表 `report/figs/g6_figs.py`。

## 负载

640x480 JPEG，2 fps，`scene_len 2`（每秒换一种场景颜色，每次回答的两帧颜色不同，答“最新一帧的颜色”）。每秒一次回答，只用上一次之后新到的 2 帧；20 s，约 20 次。指令 short / long / xlong（约 20 / 805 / 3136 token，`bench/monitor_texts.py` 任务 A），放在系统提示之后。max_tokens 8，temperature 0。每格 3 个会话。首 token 时延的稳态 = 除第一次以外的中位数。

## 各接口怎么做到（代码依据）

| 做法 | 指令 | 帧 | 谁触发回答 | 旧帧 | 支持 |
|---|---|---|---|---|---|
| vLLM-Omni `/v1/realtime`（`mode rt`） | `session.update.instructions`，只发一次 | 每帧到达即 `conversation.item.create`（一张图一条 user 消息） | 客户端每秒发 `response.create`（不带文本） | 回答后客户端 `conversation.item.delete` 删掉用过的帧和回答 | 原生（`entrypoints/openai/realtime/connection.py`：提示 = system(instructions) + 会话条目）。`response.input` 里的 `item_reference` 在 v0.34.0 被拒为无效事件，所以用删除条目的办法 |
| vLLM-Omni `/v1/video/chat/stream`（`mode vws`） | `session.config.system_prompt`，只发一次 | `video.frame`，到达即发 | 客户端每秒发 `video.query`，text 为空（Qwen 的 `should_trigger_turn` 恒为 False，不会自动回答） | `max_frames=2`：缓冲只留最近 2 帧 | 原生；服务端在帧到达时自己预热；上一轮问答（文本）放在帧之前 |
| M\* 原生 | — | — | — | — | **不支持**：`/v1/realtime` 只接音频（转写或全双工音频模型），没有视频会话接口；只能用无状态聊天接口每次重发指令 |
| M\* 补丁 C7 `/v1/video/stream`（`mode msess`） | `session.config.instructions`，只发一次 | `video.frame`，到达即发 | **服务端**每攒够 2 帧自动回答，客户端不发任何文本或触发 | 回答后这批帧清空 | 补丁 `patches/mstar-series-v0.3.0/11-C7.patch`（199 行，Rust 前端新文件 `video_session.rs` + `main.rs` 3 行）。可选 `prewarm`：攒够前每来一帧先算 [指令 + 已到的帧] |
| 对照：聊天接口（`chat-sys` / `chat-tail`） | 每次重发 | 每次只带新帧 | 每个请求 | 不带 | 两框架原生；不是本场景（客户端每次发指令文本） |

指令的 KV 复用在所有做法里都靠服务端的前缀缓存（指令总在提示开头）：vLLM-Omni 本部署 64 token 一块、只缓存整块（日志 `prefix_cache: initialized mirror [3181, 64, 2048]`）；M\* 按页（每请求命中 768 / 3072 token = 6 / 24 页 × 128）。short 指令（连模板约 50 token）不到一块，两边都命中 0。

## 服务

| 变体 | 配置 | GPU |
|---|---|---|
| vLLM-Omni | `configs/qwen3omni_vllm_omni_thinker.yaml`（thinker-only TP2，前缀缓存） | 2 卡 |
| M\* 原生 | `configs/qwen3omni_mstar_thinker_tp2.yaml`（上游 `qwen3omni_thinker_tp2` + `prefix_cache_tp`），研究改动全关，只开 M0（5880 上 Talker 的 Triton 核超共享内存上限，不开则启动失败）；C7 路由在，聊天接口不受影响 | 3 卡 |
| M\* 研究改动全开（all） | `..._bigstep_enc2_c2.yaml` + M0/M1/M3(16)/M3b/M4/C1/C2，`--encoder-cache-mb 2048` | 3 卡（编码器单独一卡） |

M\* 在 v0.3.0（`d9fd26d7`）+ 研究补丁上。所有记录 `gpu_foreign_procs` 为空。vLLM-Omni 的 long / xlong 会话第一次测时与 C7 冒烟测试重叠（01:03–01:12），已移到 `vllm-omni/records-overlap.jsonl` 并全部重测；short 未重叠，保留。

## 结果（稳态首 token 中位数 ms：short / long / xlong）

本场景（指令只发一次、只推帧）：

| | 不预热 | 预热 |
|---|---|---|
| vLLM-Omni | `/v1/realtime` 204 / 208 / 221 | `/v1/video/chat/stream` 124 / 121 / 139 |
| M\* C7 + 研究改动全开 | 204 / 209 / 216 | 156 / 158 / 165 |
| M\* C7 原生 | 279 / 崩溃 / 崩溃 | 238 / — / 崩溃 |

对照（聊天接口，每次重发指令，只带新帧）：vLLM-Omni 指令在前 153 / 158 / 171，在后 152 / 186 / 317；M\* all 指令在前 213 / 216 / 223，在后 210 / 253 / 337；M\* 原生指令在前 274（short；long 崩溃）。

每请求前缀命中：vLLM-Omni 0 / 768 / 3136（rt 与聊天接口相同；vws 含预热的帧，0–80 / 2602 / 9645），M\* 0 / 768 / 3072。正确率：指令在前与本场景各做法 100%（每格 60/60），指令在后 95%（short）。

## 结论

1. **指令的缓存能复用，两边都靠前缀缓存（原生）。** 指令在每次的提示开头，命中整块（vLLM-Omni 64 token、M\* 128 token 一页）；不到一块的短指令不缓存，但它本来也几乎不花时间。
2. **vLLM-Omni 原生就能做这个场景**，两个接口：`/v1/realtime`（指令存在会话里，客户端只发帧与不带文本的 `response.create`）与 `/v1/video/chat/stream`（`system_prompt` + `max_frames=2` + 空文本 `video.query`，服务端预热）。两者都要客户端发一个不带文本的触发消息；都不会在帧到达时自己回答（Qwen）。
3. **M\* 原生做不到**：没有视频会话接口，`/v1/realtime` 只接音频。
4. **M\* 打补丁能做到什么程度**：
   - C7（199 行）加会话接口：指令只发一次，客户端只推帧，**服务端每 2 帧自动回答，不需要任何触发消息**（vLLM-Omni 两个接口都需要）。
   - 但原生 M\* 在 TP2 下的前缀缓存不稳定：指令长到能命中时 rank 1 报 `TP ranks diverged ... whose stream here already holds tokens or has no keys`（上游 `mstar/engine/resources/kv/manager.py` 的 `adopt_cached_prefix`），整个服务退出。复现 4 次：聊天接口 long、C7 long、C7 + 预热 xlong 两次；一次 C7 xlong 会话撑过 5 轮。研究改动全开时没有出现（C7 36 个会话、聊天接口 18 个，以及 G5b/G5c 的几千个请求）。哪一项避开了它未查（推测是 C1 把开头文本单独算一步）。
   - 所以要稳定跑这个场景，M\* 需要 C7 + 研究改动（M1/M3/M3b/M4/C1/C2）。这时：不预热与 vLLM-Omni `/v1/realtime` 相同（204 / 209 / 216 对 204 / 208 / 221）；预热比 vLLM-Omni `/v1/video/chat/stream` 慢 26–37 ms（156–165 对 121–139）。
5. vLLM-Omni `/v1/realtime` 比它自己的聊天接口（指令每次重发）慢约 50 ms（204–221 对 153–171），原因未查（该端点每次回答前按会话条目渲染提示并做长度探测）。M\* C7 比 M\* 聊天接口快 5–9 ms。

## 未查

- 原生 M\* TP2 前缀缓存崩溃的触发条件与哪项研究改动避开了它。
- vLLM-Omni `/v1/realtime` 多出的约 50 ms。
- M\* C7 预热比 vLLM-Omni WS 预热慢 26–37 ms 的去向。
