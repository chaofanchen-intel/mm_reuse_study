"""M* PcieIpcAllReduce 后端自测（mm_reuse_study A1）：eager / torch.compile / CUDA 图回放，与 NCCL 结果比对。
用法：CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=external/mstar-v2 envs/mstar/bin/torchrun --nproc-per-node 2 scripts/probes/ar_pcie_backend_test.py
"""
import os
from types import SimpleNamespace
import torch
import torch.distributed as dist
from mstar.distributed.all_reduce import AllReduce, PcieIpcAllReduce

rank = int(os.environ["RANK"]); torch.cuda.set_device(rank); dev = torch.device("cuda", rank)
dist.init_process_group("nccl", device_id=dev)
grp = SimpleNamespace(cpu_group=dist.new_group([0, 1], backend="gloo"), device_group=dist.group.WORLD,
                      world_size=2, rank=rank, group_members=[0, 1], agree=lambda v: v)
be = PcieIpcAllReduce(grp, 4096 * 1024)
assert isinstance(be, AllReduce)
torch.manual_seed(rank)
w = torch.randn(2048, 2048, dtype=torch.bfloat16, device=dev) / 45


def f(x):
    y = x @ w
    y = be.all_reduce(y, dist.group.WORLD)
    return torch.nn.functional.silu(y) + 1


def ref(x):
    y = x @ w
    dist.all_reduce(y)
    return torch.nn.functional.silu(y) + 1


ok = {}
for t in (1, 7, 320, 312, 1024, 1500):
    x = torch.randn(t, 2048, dtype=torch.bfloat16, device=dev)
    ok[f"eager/{t}"] = torch.allclose(f(x).float(), ref(x).float(), atol=0.05, rtol=0.02)
cf = torch.compile(f, dynamic=True)
for t in (320, 312, 64):
    x = torch.randn(t, 2048, dtype=torch.bfloat16, device=dev)
    ok[f"compile/{t}"] = torch.allclose(cf(x).float(), ref(x).float(), atol=0.05, rtol=0.02)
# graph capture of the compiled fn, replayed with new inputs
xs = torch.randn(320, 2048, dtype=torch.bfloat16, device=dev)
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3): cf(xs)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out = cf(xs)
for i in range(5):
    xs.copy_(torch.randn(320, 2048, dtype=torch.bfloat16, device=dev))
    g.replay(); torch.cuda.synchronize()
    ok[f"graph/replay{i}"] = torch.allclose(out.float(), ref(xs).float(), atol=0.05, rtol=0.02)
# eager after replay (same stream), then on another stream
x = torch.randn(256, 2048, dtype=torch.bfloat16, device=dev)
ok["eager/after_graph"] = torch.allclose(f(x).float(), ref(x).float(), atol=0.05, rtol=0.02)
s2 = torch.cuda.Stream()
with torch.cuda.stream(s2):
    r = f(x)
torch.cuda.synchronize()
ok["eager/other_stream"] = torch.allclose(r.float(), ref(x).float(), atol=0.05, rtol=0.02)
print(rank, "ALL OK" if all(ok.values()) else ok)
dist.destroy_process_group()
