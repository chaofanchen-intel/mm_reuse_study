# v2：指令只给一次，之后只推帧（5880，2026-12-02）

设计 `docs/v2/DESIGN.md`；补丁 `patches/v2/`；汇报 `report/v2/`。汇总 `scripts/summarize_g6_v2.sh` → `5880/summary.md` / `summary.json`（合并下表各记录）。

## 场景（用户确认）

第一次请求给指令和开头几帧；之后客户端不再发任何文本，只推帧；每次回答沿用第一次的指令，只看上次回答之后新到的帧。客户端不重发“指令 + 全部帧”。

## 数据来源

| 内容 | 记录 | 时间 |
|---|---|---|
| vLLM-Omni Qwen3-Omni：rt / vws / 聊天对照 | `results/g6-instr-once/5880/vllm-omni/records.jsonl` | 12-02 下午（与 v1 G6 相同的数据；overlap 的会话已在 v1 剔除并重测） |
| M\* 上游 + 只加 C7（每步 1024） | `results/g6-instr-once/5880/mstar-c7-native/records.jsonl` | 12-02 下午 |
| M\* 逐项叠加 a0 / a / b / c / d | `results/g6-v2-ablation/5880/*/records.jsonl` | 12-02 19:00–19:50 |
| M\* v2（v0.3.0 干净检出 + `patches/v2/mstar-v0.3.0-v2.patch`） | `5880/mstar-v2/records.jsonl`；`tree.txt` 记了检出提交、补丁 sha1、服务日志里 moe_gemm 表的路径（来自检出的包内） | 12-02 20:00 |
| BAGEL 两框架 | `results/g6-v2-bagel/5880/{mstar,vllm-omni}/records.jsonl` | 12-02 20:12– |
| 崩溃条件 | `results/g6-crash/5880/{default,big}/probe.log`、`results/g6-crash-nospec/5880/default/probe.log`；KV 日志摘录 `results/g6-crash/5880/diag-log/kvdiag-crash.log` | 12-02 |
| realtime 计时 | `results/g6-diag/5880/run1-rt-trace/`（临时计时补丁 `results/g6-diag/rt-trace.diff`，已还原） | 12-02 16:51 |
| 单步 prefill / 单层 MoE | `results/g6-step-cost/5880/{vllm-omni,mstar,mstar-o2,mstar-tuned}.jsonl`、`moe_layer.jsonl` | 12-02 |

所有会话记录 `gpu_foreign_procs` 为空。

## 结果：Qwen3-Omni（稳态首 token 中位数 ms：短 / 长 / 很长指令，约 20 / 805 / 3136 token）

| | 不预热 | 预热 |
|---|---|---|
| vLLM-Omni（2 卡） | `/v1/realtime` 204 / 208 / 221 | `/v1/video/chat/stream` 124 / 121 / 139 |
| **M\* v2**（3 卡，本场景实用 2 卡） | **173 / 172 / 178** | **133 / 131 / 137** |
| M\* 上游 + 只加 C7（每步 1024） | 279 / 崩溃 / 崩溃 | 238 / — / 崩溃 |

正确率全部 60/60。每请求前缀命中：M\* 0 / 768 / 3072，vLLM-Omni 0 / 768 / 3136。

逐项叠加（很长指令，不预热 / 预热）：C7 298 / 251 → +K1 253 / 226 → +M1 256 / 199 → +M3/M3b/M4 182 / 138 → +C1/C2 199 / 142。C1/C2 没有收益，不进 v2。v2 干净检出 178 / 137，与 c 一致。全部长度见 `summary.md`。

## 结果：BAGEL

vLLM-Omni 的 BAGEL 每个提示最多 1 张图（`vllm_omni/model_executor/models/bagel/bagel.py` `OmniBagelProcessingInfo.get_supported_mm_limits` → `{"image": 1}`）；冒烟时 rt / vws / 聊天三种接口都报 `At most 1 image(s) may be provided in one prompt`。所以两框架都按每秒 1 帧、每帧回答一次比；M\* 另测每次 2 帧。

稳态首 token 中位数 ms（短 / 长 / 很长指令）：

| | 每帧回答一次（1 fps） |
|---|---|
| M\* C7（1 卡） | **338 / 347 / 368** |
| vLLM-Omni `/v1/realtime`（2 卡） | 377 / 409 / 452 |
| vLLM-Omni `/v1/video/chat/stream` | 339 / 366 / 404（正确 63 / 62 / 60 of 63） |
| 对照：聊天接口指令每次重发 | M\* 336 / 344 / 364，vLLM-Omni 331 / 363 / 401 |
| M\* C7 每次 2 帧（2 fps） | 不预热 626 / 639 / 668，预热 359 / 381 / 404 |

前缀命中每请求：两边 0 / 768 / 3072–3136。其余正确率 100%。vLLM-Omni 的第二张卡是 DiT 阶段，图生文不用。

## 三件遗留问题

1. **原生 M\* 崩溃**：提示超过每步 1024 token、分步 prefill 时，rank 0 在第 1 步还没提交时又为后一步发出前缀租约，rank 1 已按没有租约存了 1024 token，`adopt_cached_prefix` 抛 `TP ranks diverged`。默认 5/5 个会话崩，每步 16384 0/18，关投机调度（`MSTAR_MAX_CONSECUTIVE_SPEC_STEPS=0`）0/4。上游 bug；v2 用配置（16384）避开。
2. **vLLM-Omni `/v1/realtime` 慢约 50 ms**：`_handle_response_create` 先 `_truncate_prompt_items`（为算 token 数把整段会话渲染一遍，中位数 29 ms），再 `_build_full_prompt` 正式渲染一遍（31 ms）。跳过探测后 212 → 180 ms（聊天接口 158）；剩下约 22 ms 未再拆。
3. **M\* 预热慢 26–37 ms**：上游没有 RTX 5880 的 fused MoE 分块表（只有 H100 / H200 / B300 / GB200），用默认分块；单层 MoE（300 token）1.31 ms，扫出表后 0.82 ms（vLLM 0.89）。只加表：预热 251 → 226 ms；v2 全部补丁后 131–137 对 vLLM-Omni 121–139。-O2 编译无变化。单步冷 prefill 仍慢 15–36 ms（注意力核在 5880 上也没有表；ragged_attention 扫描没有产出，未继续）。

## 未做

- 崩溃的引擎级修复（v2 只用配置避开）。
- realtime 剩下约 22 ms 的拆分。
- 5880 的 ragged_attention 表。

## BAGEL 一次看 2 帧（vLLM-Omni 补丁 V2，`results/g6-v2-bagel2/5880`）

上游 vLLM-Omni 不能，原因有两处（`vllm_omni/model_executor/models/bagel/bagel.py`）：
1. `get_supported_mm_limits` 写死 `image: 1`，多于 1 张直接报错。
2. BAGEL 聊天模板（`bagel/pipeline.py`）每张图写一个 `<|image_pad|>`、中间不留 token；`get_mrope_input_positions` 把连续的图像 token 合成一个位置，几张图共用一个位置，分不清先后。

补丁 V2（`patches/v2/vllm-omni-v0.34.0-v2.patch`，14 行）：上限改成 `VLLM_OMNI_BAGEL_MAX_IMAGES`；按 `mm_features[i].mm_position.offset` 断开，每张图一个位置、依次 +1（与 M\* 的 `IMAGE_ADVANCE = 1` 相同）。图像编码 `_process_img2text_input` 本来按张做。

两图探针（`bench/two_image_probe.py`，24 对颜色不同的图）：

| | 两张按顺序都对 | 最新一张对 |
|---|---|---|
| vLLM-Omni 只放开上限（`vllm-omni-nofix/probe.jsonl`） | 11/24 | 12/24 |
| vLLM-Omni + V2 | 24/24 | 21/24 |
| M\* | 24/24 | 24/24 |

场景（每秒 2 帧、每次 2 帧，`VLLM_OMNI_BAGEL_MAX_IMAGES=2`；每个会话第一次带 3 帧、超出上限报错，不计）：最新一帧答对 / 稳态首 token（短 / 长 / 很长指令）

| | 答对 | 首 token ms |
|---|---|---|
| vLLM-Omni + V2 `/v1/realtime` | 27 / 55 / 45 of 57 | 750 / 810 / 892 |
| vLLM-Omni + V2 聊天 | 31 / 55 / 41 of 57 | 695 / 735 / 814 |
| vLLM-Omni + V2 视频流接口 | 57 / 53 / 24 of 57 | 1195 / 1274 / 1429 |
| M\* C7（`results/g6-v2-bagel`） | 57 / 57 / 57 | 626 / 639 / 668；预热 359 / 381 / 404 |

vLLM-Omni 答对率随指令变（长指令写明“先旧后新”时 96%）；M\* 全部 100%。原因未查清：对过代码，两边每张图一个位置、+1，提示结构相同（这个场景的 user 轮只有图，M\* 也走 `_render_bare`）；短指令不含颜色词，部署默认的 `repetition_penalty 1.05` 解释不了短指令最差。视频流接口的处理器是为 Qwen 写的，BAGEL 下 1.2–1.4 s。
