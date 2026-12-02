"""Thinker 的 MoE（Qwen3-Omni：128 专家，top-8，hidden 2048，每个 TP 秩的专家中间维 384）在小 token 数时的单层耗时：
M* 的 fused_experts 与 vLLM 的 fused_experts，同一块卡、同样的随机权重与路由。

CUDA_VISIBLE_DEVICES=0 envs/mstar/bin/python scripts/probes/moe_prefill_bench.py mstar
CUDA_VISIBLE_DEVICES=0 envs/vllm-omni/bin/python scripts/probes/moe_prefill_bench.py vllm
"""
import json
import sys

import torch

which = sys.argv[1]
E, H, I, TOPK = 128, 2048, 384, 8
dev = "cuda"
torch.manual_seed(0)
w1 = (torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16) * 0.02)
w2 = (torch.randn(E, H, I, device=dev, dtype=torch.bfloat16) * 0.02)
if which == "mstar":
    sys.path.insert(0, "external/mstar")
    from mstar.utils.fused_moe.runner import fused_experts as run
    call = lambda x, tw, ti: run(x, w1, w2, tw, ti)
else:
    from vllm.model_executor.layers.fused_moe import fused_experts as run
    call = lambda x, tw, ti: run(x, w1, w2, tw, ti)
out = {}
for M in (16, 64, 128, 300, 600, 1300, 2600):
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
    logits = torch.randn(M, E, device=dev, dtype=torch.float32)
    tw, ti = torch.topk(torch.softmax(logits, -1), TOPK, dim=-1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.bfloat16)
    ti = ti.to(torch.int32)
    for _ in range(5):
        call(x, tw, ti)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(20):
        s.record(); call(x, tw, ti); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort()
    out[M] = round(ts[len(ts) // 2], 3)
print(json.dumps({"which": which, "ms_per_layer_median": out}))
