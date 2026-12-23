# G6 最终版补丁（2026-12-17，第三轮）

每边一个补丁文件，相对上游原样版本。开关不打开时，打了补丁的代码行为等于上游（第三轮“原生”的数据就是这样测的）。

| 文件 | 上游版本 | 规模 |
|---|---|---|
| `mstar-v0.3.0-final.patch` | M\* v0.3.0，`d9fd26d7` | 10 个文件，+1236 / −14 行 |
| `vllm-omni-v0.34.0-final.patch` | vLLM-Omni v0.34.0，`06a28821` | 3 个文件，+118 / −4 行（12-17 版本） |
| `vllm-omni-v0.34.0-final6.patch` | vLLM-Omni v0.34.0，`06a28821` | 4 个文件，+346 / −5 行（12-21，含第五轮 realtime 改动；取代上一行） |

## M\*：最终版相对原生改了什么

| 做了什么 | 文件 | 开关 |
|---|---|---|
| 视频流接口 `/v1/video/chat/stream`（协议与 vLLM-Omni 相同），半双工 realtime `/v1/realtime?duplex=0`（图像 / 文本条目、`response.create`），两者都可预热；另有服务端自己数帧的 `/v1/video/stream` | `rust/server/src/video_session.rs`（新文件）、`main.rs`、`realtime/mod.rs` | 路由总在；`?duplex=0` 才走半双工。改完要 `cargo build --release` |
| TP2 下分块 prefill 的前缀缓存修复：一个 walk 的前缀只在第 1 块决定；TP leader 先租前缀再量长度 | `mstar/engine/engine.py`、`mstar/worker/micro_scheduler.py` | `MSTAR_F1`（默认开，`=0` 复现上游崩溃）、`MSTAR_F2=1` |
| 编码器输出按图像内容缓存（预热编过的帧，回答时不再编码）；存储走一次分配好的锁页内存、异步拷贝（第三轮） | `mstar/model/components/encoder_output_cache.py`（新文件）、`engine.py`、`qwen3_omni/submodules.py` | `--encoder-cache-mb`（`MSTAR_ENCODER_CACHE_MB`）；`MSTAR_ENCODER_CACHE_SYNC=1` 回到同步存储 |
| 相邻的图合成一次编码、一次 prefill | `qwen3_omni/qwen3_omni_model.py`、`submodules.py` | `MSTAR_GROUP_IMAGES=16` |
| 图像预处理缓存、处理过的图像文件按内容记住（不再解码 / 处理）、像素 bf16 | `qwen3_omni/qwen3_omni_model.py`、`api_server/data_worker.py` | `MSTAR_PREPROCESS_CACHE_MB=4096`、`MSTAR_MEDIA_KEYS=1`、`MSTAR_MAX_MEDIA_FILES=64` |
| 指令分词缓存：提示里第一个用户轮之前（系统块）的分词结果缓存，每次只分后面的部分（第三轮；逐 token 校验一致） | `qwen3_omni/qwen3_omni_model.py` | `MSTAR_TOKEN_CACHE=1` |
| Talker / Code2Wav 不建 CUDA 图（只为在 RTX 5880 上能启动，与本场景无关；原生也要开） | `qwen3_omni/submodules.py` | `MSTAR_SPEECH_NODES_EAGER=1` |
| BAGEL 多图相关（本场景不用） | `mstar/model/bagel/submodules.py` | — |

配置（不在补丁里）：`configs/g6final/mstar_final.yaml`（视觉编码器放第 3 张卡；CUDA 图档位加 Thinker 320/384/640/704/768、视觉编码 1280/2560；TP2 打开前缀缓存；每步预算保持上游 1024）。
RTX 5880 的 MoE 表：`configs/kernel_tables/moe_gemm/NVIDIA_RTX_5880_Ada_Generation.json`，用 `MSTAR_KERNEL_TABLES=$PWD/configs/kernel_tables` 加载（第三轮起不再放进 M\* 包里，原生跑时就没有它）。

## vLLM-Omni：最终版相对原生改了什么

| 做了什么 | 文件 | 开关（默认 = 上游） |
|---|---|---|
| 视频流：`consume_frames`（回答后取走帧，预热的 KV 能命中）、`history_messages`、`prewarm`；中途 `session.update` 换指令 | `vllm_omni/entrypoints/openai/video_stream_base.py` | 会话字段 |
| realtime：`single_render`（关闭截断时只渲染一遍）、`prewarm`（图像条目一到就预热） | `vllm_omni/entrypoints/openai/realtime/connection.py` | `session.update` 扩展字段 |
| realtime（第五轮，12-21）：`decode_on_arrival`（图像条目一到就在线程里解码成 PIL、按内容 md5 作 uuid，回答与预热直接用；预热改为解码完才开始、一次一个、回答在等时不开始、取消时仍提交再中止，与视频流相同）、`slim_echo`（`conversation.item.added / done` 回送不带图）、`size_cache`（会话大小按条目缓存，不再每插一条就把整段历史含图重新序列化） | `realtime/connection.py`、`realtime/session.py` | `session.update` 扩展字段 |
| BAGEL 一个提示多张图（本场景不用） | `vllm_omni/model_executor/models/bagel/bagel.py` | `VLLM_OMNI_BAGEL_MAX_IMAGES` |

RTX 5880 的 MoE 表：`configs/vllm_tuned/`，`VLLM_TUNED_CONFIG_FOLDER=$PWD/configs/vllm_tuned`。

## 用法

```bash
git -C external/mstar worktree add --detach ../mstar-v2 d9fd26d7
git -C external/mstar-v2 apply ../../patches/g6final/mstar-v0.3.0-final.patch
(cd external/mstar-v2/rust/server && cargo build --release)
git -C external/vllm-omni apply ../../patches/g6final/vllm-omni-v0.34.0-final.patch
STATE=ms-final ALLOWED_GPUS=0,1,6 scripts/run_g6_final_cuda.sh     # 环境变量都在脚本里
STATE=vo-final ALLOWED_GPUS=4,5 scripts/run_g6_final_cuda.sh
```

## 第四轮（2026-12-18）：M\* 交接与 allreduce

`mstar-v0.3.0-round4.patch` 打在 `mstar-v0.3.0-final.patch` 之后（`git -C external/mstar-v2 apply ../../patches/g6final/mstar-v0.3.0-round4.patch`），2 个文件。

| 做了什么 | 文件 | 开关 |
|---|---|---|
| A1：Thinker 的 TP allreduce 用 FlashInfer 0.7.2 的 PCIe IPC 实现（新后端 `pcie_ipc`），包成自定义算子，torch.compile 的前向和 CUDA 图里都能用；不支持的形状、超过上限的消息回落 NCCL。320 token 一次 110 → 70 µs（`results/g6-ar-bench/5880/ar_bench.json`） | `mstar/distributed/all_reduce.py` | 配置 `tp_allreduce: "pcie_ipc"`、`tp_allreduce_max_kb: 4096`（`configs/g6final/mstar_final_pcie.yaml`）。启动时 FlashInfer 要 JIT 编译，`CUDA_HOME` 由 `scripts/env_cuda_mstar.sh` 设好；调优表在 `~/.cache/flashinfer/0.7.2/89/autotune/pcie_ipc_all_reduce_ws2.json`，用 `AR_TUNE=1 scripts/probes/ar_bench.py` 生成 |
| A2：分组图像行的 MRoPE 位置一次读出网格、在主机上算好、一次拷上 GPU（原来每张图几次 `.item()` 同步和十几个小核函数）；结果逐位相同（200 组随机网格校验） | `mstar/model/qwen3_omni/submodules.py` | `MSTAR_A2=1` |

后端自测：`scripts/probes/ar_pcie_backend_test.py`（eager / torch.compile / CUDA 图回放 / 换流，与 NCCL 比对）。A/B：`scripts/run_g6_handoff_ab_cuda.sh`。

## 旧编号对照（第一、二轮文档里用过，正文不再用）

视频流 / realtime 接口 = C7 + C8；编码器输出缓存 = M1；相邻图合成 = M3；预处理缓存、文件记忆 = M3b、M4；Talker 不建图 = M0；MoE 表 = K1；分块前缀修复 = F1、F2；
vLLM-Omni 视频流字段 = V4（换指令 V3）、realtime 字段 = V5、BAGEL 多图 = V2。旧的分项补丁在 `patches/v2/`。

## 第五轮（2026-12-21）：vLLM-Omni realtime

`vllm-omni-v0.34.0-final6.patch` 直接打在上游上（包含 final.patch 的全部内容）。启动时加上游已有的 `--disable-websocket-compression`（M\* 用的 axum WebSocket 不压缩，关掉后两边一致）。
运行：`STATE=vo-final6 scripts/run_g6_final_cuda.sh`；客户端 `bench/instr_once.py --mode rt --single-render --decode-on-arrival --slim-echo --size-cache [--prewarm]`。
各项贡献和逐段计时见 `results/g6-rt6/NOTES.md`。

## 第六轮（2026-12-22）：M\* 交接逐段实测、编码与 Thinker 合成一个节点

`mstar-v0.3.0-round6.patch` 是相对上游 v0.3.0（d9fd26d7）的完整差异（12 个文件，含 final、round4 的全部内容），直接打在干净的 worktree 上。新增两项，都默认关：

| 做了什么 | 文件 | 开关 |
|---|---|---|
| F3：编码与 Thinker 合成一个节点。`prefill_vision` 只剩 Thinker 一个 GraphNode，输入直接是像素；视觉编码器在 Thinker 的 `prepare_inputs` 里跑，两张 TP 卡各放一份权重（约 1.1 GB）、各算一份；注意力用 torch SDPA 逐帧（代替编码器节点的 ragged 注意力资源），不捕获 CUDA 图；编码输出缓存（M1）照用。没有编码器节点那一步、编码输出的登记 / 路由 / 发送和 Thinker 的第二次调度。此模式下 `prefill_vision` 不在 KV 重建策略里（只影响显存不够时的抢占重建） | `qwen3_omni_model.py`（`FUSE_VISION`：图、状态声明、kernel_settings、重建策略、Thinker 加载编码器）、`submodules.py`（`FusedVision`、`_SdpaFrames`） | `MSTAR_FUSE_VISION=1` + `configs/g6final/mstar_fused_pcie.yaml`（配置里没有 vision_encoder 节点） |
| F4：提示里第一张图之前的文字（系统指令）单独一个 `prefill_text` walk，图和后面的文字在之后的 walk 里（只为测 walk 的固定开销，不推荐） | `qwen3_omni_model.py`（`_thinker_steps`） | `MSTAR_SPLIT_LEAD_TEXT=1` |

运行：`scripts/chain_g6_fuse.sh`（单路 → nsys → 多路，卡 0,1,2）；逐段分析 `scripts/probes/g6_handoff_nsys.py prof-warm.sqlite records-warm.jsonl`；单路汇总 `bench/fuse_summary.py results/g6-fuse/5880`。
`scripts/run_g6_final_cuda.sh` 新增 `MS_GROUP`（覆盖 `MSTAR_GROUP_IMAGES`，0 = 每帧一对 walk）；`scripts/run_g6_phase_multi_cuda.sh` 新增 `STATE=ms-fused-r4`。
