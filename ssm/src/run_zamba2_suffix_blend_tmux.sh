#!/usr/bin/env bash
set -euo pipefail

# 用法示例：
# bash ssm/src/run_zamba2_suffix_blend_tmux.sh \
#   "Prefix A" "Prefix B" "Suffix" "zamba2_suffix_blend"

PREFIX_A=${1:-"<|user|>\n请根据以下文本内容，扮演一位严谨的历史学家，用客观事实回答问题：\n\n"}
PREFIX_B=${2:-"<|user|>\n请根据以下文本内容，扮演一位活泼的讲故事姐姐，用生动童趣的语言回答问题：\n\n"}
SUFFIX=${3:-"【文本材料】\n1894年甲午战争爆发，北洋水师在黄海海战中遭到重创。次年清政府被迫签订《马关条约》，割让台湾及澎湖列岛，并赔偿巨额白银。这一事件不仅彻底改变了东亚政治格局，也极大地震惊了中国知识分子，直接促成了后来的戊戌维新变法运动。\n\n问题：甲午战争对中国当时的思想界产生了什么关键影响？\n<|assistant|>\n"}
SESSION_NAME=${4:-"zamba2_suffix_blend_v2"}
MODEL_ID=${MODEL_ID:-"Zyphra/Zamba2-1.2B-instruct"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"ssm/runs/zamba2_suffix_blend"}

SCRIPT=$(cat <<'EOS'
set -euo pipefail
cd /data/shwstone/Workspace/HiddenKV
source ~/.bashrc
conda activate HiddenKV

python ssm/src/zamba2_experiment_runner.py \
  --model-id "$MODEL_ID" \
  --prefix-a "$PREFIX_A" \
  --prefix-b "$PREFIX_B" \
  --suffix "$SUFFIX" \
  --max-new-tokens 128 \
  --warmup-ratio 0.1 \
  --device cuda \
  --dtype bfloat16 \
  --seed 42

python ssm/src/zamba2_report_builder.py \
  --phase1 "$OUTPUT_ROOT/phase1/phase1_metrics.json" \
  --phase2 "$OUTPUT_ROOT/phase2/phase2_metrics.json" \
  --phase3 "$OUTPUT_ROOT/phase3/phase3_metrics.json" \
  --output "$OUTPUT_ROOT/final_report.md"

echo "Done. Report: $OUTPUT_ROOT/final_report.md"
EOS
)

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  tmux kill-session -t "$SESSION_NAME"
fi

export MODEL_ID PREFIX_A PREFIX_B SUFFIX OUTPUT_ROOT

tmux new-session -d -s "$SESSION_NAME" "bash -lc '$SCRIPT'"
echo "tmux session started: $SESSION_NAME"
echo "attach command: tmux attach -t $SESSION_NAME"
