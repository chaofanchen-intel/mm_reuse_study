| 框架 | 臂 | 序列 | 分辨率 | 状态 | n | TTFT 中位 ms | TTFT IQR | 编码器 ms 中位 | 前缀命中中位 | 输出 token 中位 | 正确率 | 警告 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mstar | enc0-pfx0 | s1 | 512 | cov=none enc=run | 40 | 355.9 | 337.5–359.2 | 24.5 | - | 11.0 | 100% (8) | 0 |
| mstar | enc0-pfx0 | s1 | 980 | cov=none enc=run | 40 | 917.3 | 911.3–921.1 | 129.8 | - | 6.0 | 100% (8) | 0 |
| mstar | enc0-pfx0 | s2 | 512 | cov=none enc=run | 40 | 350.9 | 348.0–353.2 | 25.0 | - | 2.0 | 100% (40) | 0 |
| mstar | enc0-pfx0 | s2 | 980 | cov=none enc=run | 40 | 911.3 | 906.6–915.0 | 130.3 | - | 2.0 | 100% (40) | 0 |
| mstar | enc0-pfx0 | s3 | 512 | cov=none enc=run | 40 | 354.6 | 337.3–356.7 | 24.6 | - | 2.0 | 100% (40) | 0 |
| mstar | enc0-pfx0 | s3 | 980 | cov=none enc=run | 40 | 917.5 | 911.8–920.2 | 129.9 | - | 2.0 | 100% (40) | 0 |
| mstar | enc0-pfx0 | s4 | 512 | cov=none enc=run | 32 | 356.1 | 353.5–358.3 | 24.7 | - | 2.0 | 100% (16) | 0 |
| mstar | enc0-pfx0 | s4 | 980 | cov=none enc=run | 32 | 916.7 | 910.4–919.0 | 130.1 | - | 2.0 | 100% (16) | 0 |
| mstar | enc0-pfx1 | s1 | 512 | cov=none enc=run | 8 | 359.1 | 350.0–359.3 | 24.9 | 0.0 | 2.0 | 100% (8) | 0 |
| mstar | enc0-pfx1 | s1 | 512 | cov=partial enc=run | 32 | 186.0 | 182.1–189.0 | 38.1 | 1344.0 | 11.0 | - | 0 |
| mstar | enc0-pfx1 | s1 | 980 | cov=none enc=run | 8 | 917.8 | 904.7–921.0 | 130.5 | 0.0 | 2.0 | 100% (8) | 0 |
| mstar | enc0-pfx1 | s1 | 980 | cov=partial enc=run | 32 | 331.9 | 328.7–334.9 | 142.4 | 4864.0 | 11.0 | - | 0 |
| mstar | enc0-pfx1 | s2 | 512 | cov=none enc=run | 40 | 353.9 | 351.5–357.4 | 25.3 | 0.0 | 2.0 | 100% (40) | 0 |
| mstar | enc0-pfx1 | s2 | 980 | cov=none enc=run | 40 | 915.8 | 912.9–919.8 | 130.3 | 0.0 | 2.0 | 100% (40) | 0 |
| mstar | enc0-pfx1 | s3 | 512 | cov=none enc=run | 40 | 358.6 | 356.9–360.6 | 25.3 | 0.0 | 2.0 | 100% (40) | 0 |
| mstar | enc0-pfx1 | s3 | 980 | cov=none enc=run | 40 | 919.3 | 916.7–922.9 | 130.4 | 0.0 | 2.0 | 100% (40) | 0 |
| mstar | enc0-pfx1 | s4 | 512 | cov=full enc=run | 16 | 132.3 | 128.4–135.3 | 37.2 | 1408.0 | 2.0 | 100% (8) | 0 |
| mstar | enc0-pfx1 | s4 | 512 | cov=none enc=run | 8 | 360.2 | 352.0–361.3 | 24.8 | 0.0 | 2.0 | 100% (8) | 0 |
| mstar | enc0-pfx1 | s4 | 512 | cov=partial enc=run | 8 | 180.6 | 176.4–182.9 | 37.9 | 1344.0 | 2.0 | - | 0 |
| mstar | enc0-pfx1 | s4 | 980 | cov=full enc=run | 24 | 278.1 | 276.2–280.4 | 143.5 | 4928.0 | 2.0 | 100% (8) | 0 |
| mstar | enc0-pfx1 | s4 | 980 | cov=none enc=run | 8 | 920.3 | 911.4–923.6 | 130.0 | 0.0 | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx0 | s1 | 512 | cov=none enc=cache | 32 | 336.6 | 332.5–340.4 | - | - | 11.0 | - | 0 |
| mstar | m1-pfx0 | s1 | 512 | cov=none enc=run | 8 | 362.6 | 361.1–366.7 | 31.4 | - | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx0 | s1 | 980 | cov=none enc=cache | 32 | 800.1 | 794.6–803.3 | - | - | 11.0 | - | 0 |
| mstar | m1-pfx0 | s1 | 980 | cov=none enc=run | 8 | 945.1 | 938.6–951.0 | 162.3 | - | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx0 | s2 | 512 | cov=none enc=cache | 32 | 329.3 | 325.2–330.6 | - | - | 2.0 | 100% (32) | 0 |
| mstar | m1-pfx0 | s2 | 512 | cov=none enc=run | 8 | 361.5 | 356.4–363.9 | 30.0 | - | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx0 | s2 | 980 | cov=none enc=cache | 32 | 789.3 | 764.3–792.6 | - | - | 2.0 | 100% (32) | 0 |
| mstar | m1-pfx0 | s2 | 980 | cov=none enc=run | 8 | 942.1 | 928.5–946.2 | 161.7 | - | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx0 | s3 | 512 | cov=none enc=run | 40 | 363.3 | 360.2–366.7 | 31.0 | - | 2.0 | 100% (40) | 0 |
| mstar | m1-pfx0 | s3 | 980 | cov=none enc=run | 40 | 946.2 | 921.5–950.3 | 161.2 | - | 2.0 | 100% (40) | 0 |
| mstar | m1-pfx0 | s4 | 512 | cov=none enc=cache | 24 | 333.2 | 328.0–337.0 | - | - | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx0 | s4 | 512 | cov=none enc=run | 8 | 361.0 | 354.1–365.5 | 30.1 | - | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx0 | s4 | 980 | cov=none enc=cache | 24 | 794.9 | 782.0–796.4 | - | - | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx0 | s4 | 980 | cov=none enc=run | 8 | 944.3 | 938.0–948.7 | 161.3 | - | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx1 | s1 | 512 | cov=none enc=run | 8 | 367.9 | 361.1–369.3 | 31.2 | 0.0 | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx1 | s1 | 512 | cov=partial enc=cache | 32 | 150.2 | 131.4–154.7 | - | 1344.0 | 11.0 | - | 0 |
| mstar | m1-pfx1 | s1 | 980 | cov=none enc=run | 8 | 950.4 | 947.1–956.4 | 162.6 | 0.0 | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx1 | s1 | 980 | cov=partial enc=cache | 32 | 202.7 | 198.7–205.3 | - | 4864.0 | 11.0 | - | 0 |
| mstar | m1-pfx1 | s2 | 512 | cov=none enc=cache | 32 | 329.1 | 326.5–331.8 | - | 0.0 | 2.0 | 100% (32) | 0 |
| mstar | m1-pfx1 | s2 | 512 | cov=none enc=run | 8 | 369.8 | 364.5–372.2 | 33.4 | 0.0 | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx1 | s2 | 980 | cov=none enc=cache | 32 | 789.3 | 772.9–794.0 | - | 0.0 | 2.0 | 100% (32) | 0 |
| mstar | m1-pfx1 | s2 | 980 | cov=none enc=run | 8 | 931.0 | 922.1–955.2 | 162.1 | 0.0 | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx1 | s3 | 512 | cov=none enc=run | 40 | 364.1 | 360.6–369.3 | 31.2 | 0.0 | 2.0 | 100% (40) | 0 |
| mstar | m1-pfx1 | s3 | 980 | cov=none enc=run | 40 | 950.3 | 945.2–959.1 | 162.5 | 0.0 | 2.0 | 100% (40) | 0 |
| mstar | m1-pfx1 | s4 | 512 | cov=full enc=cache | 16 | 99.9 | 98.8–101.7 | - | 1408.0 | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx1 | s4 | 512 | cov=none enc=run | 8 | 364.9 | 355.6–370.4 | 31.3 | 0.0 | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx1 | s4 | 512 | cov=partial enc=cache | 8 | 149.9 | 145.9–153.0 | - | 1344.0 | 2.0 | - | 0 |
| mstar | m1-pfx1 | s4 | 980 | cov=full enc=cache | 24 | 146.1 | 144.3–150.1 | - | 4928.0 | 2.0 | 100% (8) | 0 |
| mstar | m1-pfx1 | s4 | 980 | cov=none enc=run | 8 | 950.5 | 942.7–962.6 | 162.0 | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx0 | s1 | 512 | cov=none enc=cache | 32 | 228.1 | 226.9–229.3 | - | 0.0 | 6.5 | - | 0 |
| vllm-omni | enc1-pfx0 | s1 | 512 | cov=none enc=run | 8 | 274.8 | 273.5–275.8 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx0 | s1 | 980 | cov=none enc=cache | 32 | 627.7 | 624.5–629.7 | - | 0.0 | 8.0 | - | 0 |
| vllm-omni | enc1-pfx0 | s1 | 980 | cov=none enc=run | 8 | 877.8 | 875.9–878.1 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx0 | s2 | 512 | cov=none enc=cache | 32 | 228.1 | 226.6–228.8 | - | 0.0 | 2.0 | 100% (32) | 0 |
| vllm-omni | enc1-pfx0 | s2 | 512 | cov=none enc=run | 8 | 275.3 | 272.7–276.9 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx0 | s2 | 980 | cov=none enc=cache | 32 | 631.7 | 630.3–633.1 | - | 0.0 | 2.0 | 100% (32) | 0 |
| vllm-omni | enc1-pfx0 | s2 | 980 | cov=none enc=run | 8 | 873.6 | 870.8–875.3 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx0 | s3 | 512 | cov=none enc=run | 40 | 275.0 | 273.6–276.7 | - | 0.0 | 2.0 | 100% (40) | 0 |
| vllm-omni | enc1-pfx0 | s3 | 980 | cov=none enc=run | 40 | 876.6 | 873.8–879.2 | - | 0.0 | 2.0 | 100% (40) | 0 |
| vllm-omni | enc1-pfx0 | s4 | 512 | cov=none enc=cache | 24 | 230.4 | 229.1–232.0 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx0 | s4 | 512 | cov=none enc=run | 8 | 276.0 | 275.8–277.4 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx0 | s4 | 980 | cov=none enc=cache | 24 | 629.8 | 626.1–632.5 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx0 | s4 | 980 | cov=none enc=run | 8 | 874.9 | 872.4–876.4 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx1 | s1 | 512 | cov=none enc=run | 8 | 275.3 | 274.9–278.5 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx1 | s1 | 512 | cov=partial enc=cache | 32 | 85.2 | 84.4–86.7 | - | 1344.0 | 8.0 | - | 0 |
| vllm-omni | enc1-pfx1 | s1 | 980 | cov=none enc=run | 8 | 875.1 | 870.8–876.0 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx1 | s1 | 980 | cov=partial enc=cache | 32 | 118.9 | 114.3–121.9 | - | 4864.0 | 8.0 | - | 0 |
| vllm-omni | enc1-pfx1 | s2 | 512 | cov=none enc=cache | 32 | 228.5 | 227.8–229.7 | - | 0.0 | 2.0 | 100% (32) | 0 |
| vllm-omni | enc1-pfx1 | s2 | 512 | cov=none enc=run | 8 | 275.8 | 274.0–276.5 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx1 | s2 | 980 | cov=none enc=cache | 32 | 631.3 | 628.6–633.2 | - | 0.0 | 2.0 | 100% (32) | 0 |
| vllm-omni | enc1-pfx1 | s2 | 980 | cov=none enc=run | 8 | 875.4 | 873.3–877.6 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx1 | s3 | 512 | cov=none enc=run | 40 | 274.8 | 273.3–276.9 | - | 0.0 | 2.0 | 100% (40) | 0 |
| vllm-omni | enc1-pfx1 | s3 | 980 | cov=none enc=run | 40 | 872.6 | 835.2–877.6 | - | 0.0 | 2.0 | 100% (40) | 0 |
| vllm-omni | enc1-pfx1 | s4 | 512 | cov=full enc=skip | 16 | 84.4 | 81.5–86.4 | - | 1408.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx1 | s4 | 512 | cov=none enc=run | 8 | 276.3 | 275.4–278.8 | - | 0.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx1 | s4 | 512 | cov=partial enc=cache | 8 | 84.8 | 84.8–86.2 | - | 1344.0 | 2.0 | - | 0 |
| vllm-omni | enc1-pfx1 | s4 | 980 | cov=full enc=skip | 24 | 119.5 | 117.4–122.0 | - | 4928.0 | 2.0 | 100% (8) | 0 |
| vllm-omni | enc1-pfx1 | s4 | 980 | cov=none enc=run | 8 | 872.9 | 867.3–876.0 | - | 0.0 | 2.0 | 100% (8) | 0 |
