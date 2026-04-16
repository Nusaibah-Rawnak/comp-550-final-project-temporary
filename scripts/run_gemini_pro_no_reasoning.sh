#!/bin/bash

# Load conda environment
if [ -f ~/.zshrc ]; then
    source ~/.zshrc
elif [ -f ~/.bash_profile ]; then
    source ~/.bash_profile
fi
conda activate iwisdm+plot

MODEL="google/gemini-3.1-pro-preview"
NUM_RUNS=3
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

for i in $(seq 0 $((NUM_RUNS-1))); do
    echo "========================================="
    echo "Starting $MODEL (No Reasoning) - Run $i"
    echo "========================================="
    # Note: Using the --disable-reasoning flag which maps to extra_body={"reasoning": {"enabled": False}}
    python "$SCRIPT_DIR/eval_pipeline.py" --model "$MODEL" --run-id "$i" --results-root "../data/results" --disable-reasoning --tag "no_reasoning"
done
echo "Finished all runs for $MODEL (No Reasoning)."