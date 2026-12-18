cd /home/chaofan/workspaces/mm_reuse_study
until grep -q "完成 vo-final" results/g6-final/run-vo-final.log; do sleep 20; done
STATE=vo-final NCAM=3 ALLOWED_GPUS=4,5 PORT=18592 scripts/run_g6_final_multi_cuda.sh > results/g6-final/run-multi-vo-final.log 2>&1
STATE=vo-final TAG=sw-vo-final ALLOWED_GPUS=4,5 PORT=18594 scripts/run_g6_final_switch_cuda.sh > results/g6-final/run-sw-vo-final.log 2>&1
EXP=g6-nsys-final PHASES=vo ALLOWED_GPUS=4,5 scripts/run_g6_nsys_cuda.sh > results/g6-final/run-nsys-vo.log 2>&1
echo CHAIN_C_DONE >> results/g6-final/chains.log
