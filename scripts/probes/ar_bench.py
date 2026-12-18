"""TP2 all-reduce 微基准：NCCL vs FlashInfer PCIe IPC（pcie_ipc_ar）vs vLLM 自定义核（flashinfer vllm_ar）。
消息 = token 数 × 2048 × bf16（Qwen3-Omni Thinker 的 hidden），eager 与 CUDA 图回放各测一遍。
用法：CUDA_VISIBLE_DEVICES=2,3 envs/mstar/bin/torchrun --nproc-per-node 2 scripts/probes/ar_bench.py [--out f.json]
"""
import argparse, json, os, time
import torch
import torch.distributed as dist

p = argparse.ArgumentParser(); p.add_argument("--out"); p.add_argument("--iters", type=int, default=200)
a = p.parse_args()
rank = int(os.environ["RANK"]); torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
g = dist.new_group([0, 1], backend="gloo")
H = 2048; TOKENS = [128, 256, 320, 384, 512, 640, 768, 1024]
dev = torch.device("cuda", rank)


def timeit(fn, graph, rebind=None):
    if graph:
        torch.cuda.synchronize()
        if rebind: rebind()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): fn()
        torch.cuda.current_stream().wait_stream(s)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            for _ in range(10): fn()
        torch.cuda.synchronize()
        if rebind: rebind()
        run = cg.replay; per = 10
    else:
        run = fn; per = 1
    for _ in range(10): run()
    torch.cuda.synchronize(); dist.barrier()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n = max(1, a.iters // per)
    e0.record()
    for _ in range(n): run()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (n * per)   # µs / call


res = {}
# NCCL
for t in TOKENS:
    x = torch.randn(t, H, dtype=torch.bfloat16, device=dev)
    res[f"nccl/{t}/eager"] = timeit(lambda: dist.all_reduce(x), False)
    res[f"nccl/{t}/graph"] = timeit(lambda: dist.all_reduce(x), True)

# FlashInfer PCIe IPC
try:
    from flashinfer.comm.pcie_ipc_ar import PcieIpcAllReduceWorkspace
    ws = PcieIpcAllReduceWorkspace(group=g, max_numel=max(TOKENS) * H, dtype=torch.bfloat16)
    if os.environ.get("AR_TUNE", "0") == "1":
        ws.tune([H])
    ws.prepare([(t, H) for t in TOKENS])
    ref_ok = True
    for t in TOKENS:
        x = torch.randn(t, H, dtype=torch.bfloat16, device=dev); out = torch.empty_like(x)
        y = x.clone(); dist.all_reduce(y)
        ws.all_reduce(x, out=out); torch.cuda.synchronize()
        ref_ok &= bool(torch.allclose(out.float(), y.float(), atol=0.1, rtol=0.02))
        res[f"pcie_ipc/{t}/eager"] = timeit(lambda: ws.all_reduce(x, out=out), False)
        res[f"pcie_ipc/{t}/graph"] = timeit(lambda: ws.all_reduce(x, out=out), True, ws.rebind_stream)
        torch.cuda.synchronize(); ws.rebind_stream()
    res["pcie_ipc/correct"] = ref_ok
except Exception as e:  # noqa: BLE001
    res["pcie_ipc/error"] = repr(e)

# vLLM custom all-reduce（flashinfer 移植），未注册缓冲：每次先拷进共享的 reg_buffer
try:
    import flashinfer.comm as fc
    from flashinfer.comm.cuda_ipc import create_shared_buffer
    meta = create_shared_buffer(fc.vllm_meta_size() + 2 * max(TOKENS) * H * 2, group=g)
    buf = create_shared_buffer(max(TOKENS) * H * 2, group=g)
    rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=dev)
    fa = fc.vllm_init_custom_ar(meta, rank_data, rank, False)
    fc.vllm_register_buffer(fa, buf)
    ok = True
    for t in TOKENS:
        x = torch.randn(t, H, dtype=torch.bfloat16, device=dev); out = torch.empty_like(x)
        y = x.clone(); dist.all_reduce(y)
        fc.vllm_all_reduce(fa, x, out, buf[rank], t * H * 2, 36); torch.cuda.synchronize()
        ok &= bool(torch.allclose(out.float(), y.float(), atol=0.1, rtol=0.02))
        res[f"vllm_ar/{t}/eager"] = timeit(lambda: fc.vllm_all_reduce(fa, x, out, buf[rank], t * H * 2, 36), False)
    res["vllm_ar/correct"] = ok
except Exception as e:  # noqa: BLE001
    res["vllm_ar/error"] = repr(e)

if rank == 0:
    print(f"{'tokens':>7} " + " ".join(f"{k:>16}" for k in ("nccl eager", "nccl graph", "pcie eager", "pcie graph", "vllm eager", "vllm graph")))
    for t in TOKENS:
        row = [res.get(f"{b}/{t}/{m}") for b in ("nccl", "pcie_ipc", "vllm_ar") for m in ("eager", "graph")]
        print(f"{t:>7} " + " ".join(f"{v:16.1f}" if isinstance(v, float) else f"{'—':>16}" for v in row))
    print({k: v for k, v in res.items() if not isinstance(v, float)})
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
dist.destroy_process_group()
