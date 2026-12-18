# g6-v2-nsys（2026-12-16，作废）

本机 nsys 2022.4.2 读不了当前驱动的 CUDA 跟踪：QdstrmImporter 报 "Unknown driver API function index: 719"，
处理到约 1100 个核函数就中断，导出的 .nsys-rep / .sqlite 不完整（只覆盖抓取窗口的开头）。原始 .qdstrm（各 2.6 GB）已删除。
报告第 10.4 节改用 M* 的 --log-stats 时间线（results/g6-v2-breakdown/5880/mstar-v2/breakdown.json）。
vLLM-Omni 一侧没有抓完就停了。
