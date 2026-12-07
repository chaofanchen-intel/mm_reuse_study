"""每张卡已用显存（MiB），一行一张："索引, MiB"。nvidia-smi 不可用时（如 NVML 与驱动版本不匹配）给 free_gpus 用。
按 PCI 顺序编号，与 nvidia-smi / CUDA_VISIBLE_DEVICES 一致。本进程在每张卡上建一个 CUDA 上下文（约 350 MiB），查完即退出。
"""
import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.pop("CUDA_VISIBLE_DEVICES", None)

import torch  # noqa: E402

for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    used = (total - free) / 2**20
    print(f"{i}, {used:.0f}")
