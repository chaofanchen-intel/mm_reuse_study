#!/usr/bin/env bash
# v2 汇总：合并 v2 用到的全部记录 → results/g6-v2/5880/summary.json / summary.md（图表读它）。
cd /home/chaofan/workspaces/mm_reuse_study
recs=(results/g6-instr-once/5880/vllm-omni/records.jsonl results/g6-instr-once/5880/mstar-c7-native/records.jsonl results/g6-v2/5880/mstar-v2/records.jsonl results/g6-v2-ablation/5880/*/records.jsonl)
for f in results/g6-v2-bagel/5880/*/records.jsonl results/g6-v2-bagel2/5880/vllm-omni/records.jsonl; do [[ -f $f ]] && recs+=("$f"); done
envs/mstar/bin/python -m bench.instr_once_summary "${recs[@]}" --json results/g6-v2/5880/summary.json > results/g6-v2/5880/summary.md
