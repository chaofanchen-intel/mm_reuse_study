cd /home/chaofan/workspaces/mm_reuse_study
until grep -q "完成 vo-native" results/g6-final/run-vo-native.log; do sleep 20; done
STATE=ms-native-prefix ALLOWED_GPUS=2,3,7 PORT=18584 scripts/run_g6_final_cuda.sh > results/g6-final/run-ms-native-prefix.log 2>&1
STATE=ms-final-enc0 NCAM=3 ALLOWED_GPUS=2,3,7 PORT=18591 scripts/run_g6_final_multi_cuda.sh > results/g6-final/run-multi-ms-final-enc0.log 2>&1
echo CHAIN_B_DONE >> results/g6-final/chains.log
