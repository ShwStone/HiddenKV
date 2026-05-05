#!/usr/bin/env bash
set -euo pipefail
cd /data/shwstone/Workspace/HiddenKV
source ~/.bashrc
source ~/.conda/envs/HiddenKV/bin/activate || source "/home/shwstone/miniconda3/etc/profile.d/conda.sh" && conda activate HiddenKV

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

OUTPUT="ssm/runs/v2_exp"
mkdir -p "$OUTPUT"

PREFIX_A=$'<|user|>\n请根据以下文本内容，扮演一位严谨的历史学家，用客观事实回答问题：\n\n'
PREFIX_B=$'<|user|>\n请根据以下文本内容，扮演一位活泼的讲故事姐姐，用生动童趣的语言回答问题：\n\n'
SUFFIX=$'【文本材料】\n1894年甲午战争爆发，北洋水师在黄海海战中遭到重创。次年清政府被迫签订《马关条约》，割让台湾及澎湖列岛，并赔偿巨额白银。这一事件不仅彻底改变了东亚政治格局，也极大地震惊了中国知识分子，直接促成了后来的戊戌维新变法运动。\n\n问题：甲午战争对中国当时的思想界产生了什么关键影响？\n<|assistant|>\n'

python -u ssm/src/zamba2_experiment_runner.py \
  --model-id "Zyphra/Zamba2-1.2B-instruct" \
  --prefix-a "$PREFIX_A" \
  --prefix-b "$PREFIX_B" \
  --suffix "$SUFFIX" \
  --max-new-tokens 128 \
  --warmup-ratio 0.1 \
  --device cuda \
  --dtype bfloat16 \
  --seed 42 \
  --output-root "$OUTPUT" > "$OUTPUT/run.log" 2>&1

python -u ssm/src/zamba2_report_builder.py \
  --phase1 "$OUTPUT/phase1/phase1_metrics.json" \
  --phase2 "$OUTPUT/phase2/phase2_metrics.json" \
  --phase3 "$OUTPUT/phase3/phase3_metrics.json" \
  --output "$OUTPUT/final_report.md" >> "$OUTPUT/run.log" 2>&1

echo DONE >> "$OUTPUT/run.log"
