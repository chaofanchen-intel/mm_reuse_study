# v2 补丁：场景六（指令只发一次，之后只推帧）

> 2026-12-17 起的最终版补丁（每边一个文件、原生 / 最终版两种状态）在 `patches/g6final/`；本目录是第一、二轮的分项补丁，编号对照见 `patches/g6final/README.md`。

M\*（v0.3.0，`d9fd26d7`）的系列补丁见下；vLLM-Omni（v0.34.0）Qwen3-Omni 原生支持本场景，为 BAGEL 一次看多帧加了补丁 V2、为视频流接口中途换指令加了补丁 V3（文末，合在一个文件里）。v1 的全部补丁归档在 `../v1/`。

| 文件 | 编号 | 内容 | 改动行 | 开关 |
|---|---|---|---|---|
| `mstar-series-v0.3.0/00-M0.patch` | M0 | Qwen3-Omni Talker / Code2Wav 不建 CUDA 图。5880 上 Talker 的 Triton 核超共享内存上限，不开则启动失败；与复用无关 | 10 | `MSTAR_SPEECH_NODES_EAGER=1` |
| `01-M1.patch` | M1 | 编码器输出缓存（按图像内容哈希）：预热时编码过的帧，回答时不再编码 | 226 | `--encoder-cache-mb 2048`（`MSTAR_ENCODER_CACHE_MB`） |
| `02-M3.patch` | M3 | 相邻图像合成一个 walk（一次回答的 2 帧一次编码、一次 prefill） | 107 | `MSTAR_GROUP_IMAGES=16` |
| `03-M3b.patch` | M3b | 图像预处理缓存、data worker 计时 | 78 | `MSTAR_PREPROCESS_CACHE_MB=4096` |
| `04-M4.patch` | M4 | 媒体键随图发送、bf16 像素、不存解码图、文件记忆 | 111 | `MSTAR_MEDIA_KEYS=1 MSTAR_MAX_MEDIA_FILES=64` |
| `05-C7.patch` | C7 | Rust 前端 WS `/v1/video/stream`：`session.config` 只发一次指令，之后客户端只发 `video.frame`；服务端每 `frames_per_turn` 帧自动回答（不需要任何触发消息），回答后清空；可选 `prewarm`；中途 `session.update` 只换指令（帧保留；开 `prewarm` 时立即按新指令预热：[新指令 + 待答帧，没有则上一轮最后一帧]） | 229 | 路由总在；不用就不影响其他接口 |
| `06-K1.patch` | K1 | RTX 5880 Ada 的 fused MoE 分块表（`mstar/kernels/tables/moe_gemm/`），Qwen3-Omni Thinker 的形状 | 40 | 自动按 GPU 名读取 |
| `mstar-v0.3.0-v2.patch` | | 以上合在一起 | | |
| `07-C8.patch`（12-16，不在合并补丁里） | C8 | Rust 前端：`/v1/video/chat/stream`（vLLM-Omni 视频流协议；会话字段 `prewarm` / `consume_frames` / `history_messages`）与 `/v1/realtime?duplex=0`（半双工 realtime：图像 / 文本条目、`response.create`、可选 `prewarm`）。用于同一接口比两框架 | 399 | 路由总在；`?duplex=0` 才走半双工 |
| `08-F1F2.patch`（12-16，不在合并补丁里） | F1 / F2 | TP2 + 前缀缓存 + 分块 prefill 的修复。F1：一个 walk 的前缀只在第 1 块决定（修 `TP ranks diverged`）；F2：TP leader 先租前缀再量长度（分块照样命中） | 23 | F1 总开；F2 `MSTAR_F2=1` |

07、08 在 06-K1 之上生成（`external/mstar-v2` 工作树相对 C7 / HEAD 的差）。打完 07 要重新 `cargo build --release`。

另需配置（不打 08 时）：Thinker 每步预算 16384，`configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml`。上游默认 1024 时，指令 + 帧超过 1024 token 的提示分几步 prefill，原生 TP2 前缀缓存会崩（`TP ranks diverged`，见 `docs/v2/DESIGN.md` 第 7.1 节）。这是上游的 bug，v2 用配置避开，没有改引擎。

不在 v2 里（试过，或属于别的场景）：
- C1 / C2（前缀覆盖的图不编码、提前编码）：在本场景没有收益（逐项叠加 d 比 c 不预热慢 11–17 ms，预热持平），去掉。
- C4 / C6（客户端发帧引用、预热组）：是 v1 场景五“客户端整包重发”用的，本场景不重发。
- diag、G（BAGEL XPU 图）。

## 用法

```bash
cd external/mstar && git checkout d9fd26d7 && git apply ../../patches/v2/mstar-v0.3.0-v2.patch
(cd rust/server && cargo build --release)          # C7 在 Rust 前端里
export MSTAR_SPEECH_NODES_EAGER=1 MSTAR_GROUP_IMAGES=16 MSTAR_PREPROCESS_CACHE_MB=4096 MSTAR_MEDIA_KEYS=1 MSTAR_MAX_MEDIA_FILES=64
scripts/serve_mstar_cuda.sh --name m --model qwen3_omni --config configs/qwen3omni_mstar_thinker_tp2_bigstep.yaml \
  --gpus 0,1,2 --port 18502 --encoder-cache-mb 2048 --out /tmp/m --wait
envs/mstar/bin/python -m bench.instr_once --server-dir /tmp/m --mode msess --prewarm --instr xlong --out /tmp/r.jsonl
```

## 生成

```bash
python scripts/patches/v2/make_mstar_v2.py --upto M4
```

从 `external/mstar` 工作树（含 v1 全部改动）借用 v1 的逐项剥离（`scripts/patches/split_mstar_series.py`），取 M0..M4 的前缀，叠上 C7 与 K1，在临时 worktree 里逐项提交导出，最后检查合并补丁能干净地打在上游 HEAD 上。

## vLLM-Omni：`vllm-omni-v0.34.0-v2.patch`（V2 + V3）

### V2：BAGEL 一个提示放多张图

上游 BAGEL 一个提示最多 1 张图，三种接口都报 `At most 1 image(s) may be provided in one prompt`。只放开上限不够，要改两处（都在 `vllm_omni/model_executor/models/bagel/bagel.py`，14 行）：

1. `OmniBagelProcessingInfo.get_supported_mm_limits`：上限改成 `VLLM_OMNI_BAGEL_MAX_IMAGES`（默认 1 = 上游）。图像理解那条路本身是按张处理的（每张图单独 ViT 编码、单独加首尾标记，提示里每张图一段）。
2. `get_mrope_input_positions`：BAGEL 的聊天模板（`bagel/pipeline.py`）每张图写一个 `<|image_pad|>`，中间不留任何 token；展开后几张图连成一段图像 token，原代码把连续的图像 token 合成**一个位置**，于是几张图共用一个位置、模型分不清先后。补丁按每张图的起点（`mm_features[i].mm_position.offset`）断开，每张图一个位置、依次 +1（与 M\* 的 BAGEL 实现相同：`mstar/model/bagel/submodules.py` 的 `IMAGE_ADVANCE = 1`）。

验证（`bench/two_image_probe.py`，24 对颜色不同的图，问两张各是什么颜色 / 最新一张是什么颜色）：只做第 1 处 11/24、12/24（颜色都认出来了，先后像抛硬币）；两处都做 24/24、21/24。数据 `results/g6-v2-bagel2/5880/`。

用法：`git -C external/vllm-omni apply ../../patches/v2/vllm-omni-v0.34.0-v2.patch`，服务启动前 `export VLLM_OMNI_BAGEL_MAX_IMAGES=2`。

### V3：`/v1/video/chat/stream` 中途换指令

上游 `session.config` 只在连接开头收一次，中途再发报 `Unknown type`；`/v1/realtime` 原生支持中途 `session.update`，不用改。
V3（`vllm_omni/entrypoints/openai/video_stream_base.py`，15 行）：消息循环里加 `session.update {"system_prompt": ...}`——等当前回答结束、取消预热，换 `system_prompt`，清掉旧指令下的问答历史（帧保留），回 `session.updated`，再按新指令预热已缓冲的帧。实验 `results/g6-v2-switch/`。

## vLLM-Omni：`vllm-omni-v0.34.0-V4V5.patch`（12-16，打在 V2 + V3 之上）

- V4（`video_stream_base.py`，+26 行）：`session.config` 加 `prewarm`（默认 true）、`consume_frames`（默认 false：回答后清空帧缓冲）、`history_messages`（默认 2）。上游缓冲满只丢最老一帧、回答后不清空，预热时的帧位置与回答时错开一位，预热的帧 KV 用不上；`consume_frames: true` 后能用上。
- V5（`realtime/connection.py`，+64 行）：`session.update` 扩展字段 `prewarm`（图像条目到达且没有进行中的回答时，用 `max_tokens=1` 预热当前会话）与 `single_render`（`truncation: disabled` 时跳过为算长度的第一遍渲染，由正式渲染检查长度上限）。上游按 `extra="ignore"` 解析会话事件，扩展字段被丢掉，所以从原始 JSON 读。
- 默认值都等于上游行为。实验 `results/g6-v2-unified/`，报告 `report/v2/deep/g6_deep_dive.html` 第 7 节。
