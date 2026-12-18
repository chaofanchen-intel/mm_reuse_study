# vLLM fused-MoE 调优表（RTX 5880 Ada）

vLLM 0.34.0 的 wheel 里没有 RTX 5880 的 fused-MoE 表，服务日志：
`Using default MoE config. Performance might be sub-optimal! Config file not found at .../E=128,N=384,device_name=NVIDIA_RTX_5880_Ada_Generation.json`。

`E=128,N=384,...json`（Qwen3-Omni Thinker TP2 的专家形状）复制自
`~/workspaces/Inference_Engine_Investigation_Repo/exps/configs/vllm_omni/tuned/`（该仓库用 vLLM 自带的 benchmark_moe 在本机 5880 上调出，表内记 triton 3.7.1）。
用法：`VLLM_TUNED_CONFIG_FOLDER=$PWD/configs/vllm_tuned`（scripts/run_g6_v2_unified_cuda.sh 的 vot 阶段）。
