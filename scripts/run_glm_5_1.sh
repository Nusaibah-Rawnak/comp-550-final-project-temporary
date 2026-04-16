#!/bin/bash

# Load conda environment
if [ -f ~/.zshrc ]; then
    source ~/.zshrc
elif [ -f ~/.bash_profile ]; then
    source ~/.bash_profile
fi
conda activate iwisdm+plot

MODEL="z-ai/glm-5.1"
NUM_RUNS=3
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

for i in $(seq 0 $((NUM_RUNS-1))); do
    echo "========================================="
    echo "Starting $MODEL - Run $i"
    echo "========================================="
    python "$SCRIPT_DIR/eval_pipeline.py" --model "$MODEL" --run-id "$i" --results-root "../data/results" --concurrency 100
done
echo "Finished all runs for $MODEL."
