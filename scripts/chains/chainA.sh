cd /home/chaofan/workspaces/mm_reuse_study
until grep -q "完成 ms-final" results/g6-final/run-ms-final.log; do sleep 20; done
STATE=ms-native ALLOWED_GPUS=0,1,6 PORT=18583 scripts/run_g6_final_cuda.sh > results/g6-final/run-ms-native.log 2>&1
STATE=ms-final NCAM=3 ALLOWED_GPUS=0,1,6 PORT=18590 scripts/run_g6_final_multi_cuda.sh > results/g6-final/run-multi-ms-final.log 2>&1
STATE=ms-final TAG=sw-ms-final ALLOWED_GPUS=0,1,6 PORT=18593 scripts/run_g6_final_switch_cuda.sh > results/g6-final/run-sw-ms-final.log 2>&1
EXP=g6-nsys-final PHASES=ms-final ALLOWED_GPUS=0,1,6 scripts/run_g6_nsys_cuda.sh > results/g6-final/run-nsys-ms-final.log 2>&1
echo CHAIN_A_DONE >> results/g6-final/chains.log
