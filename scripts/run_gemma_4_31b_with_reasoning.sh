#!/bin/bash

if [ -f ~/.zshrc ]; then
    source ~/.zshrc
elif [ -f ~/.bash_profile ]; then
    source ~/.bash_profile
fi
conda activate iwisdm+plot

MODEL="google/gemma-4-31b-it"
NUM_RUNS=3
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

for i in $(seq 0 $((NUM_RUNS-1))); do
    echo "========================================="
    echo "Starting $MODEL (With Reasoning) - Run $i"
    echo "========================================="
    # enable_reasoning is the default name to distinguish from the plain no-reasoning run
    python "$SCRIPT_DIR/eval_pipeline.py" --model "$MODEL" --run-id "$i" --results-root "../data/results" --enable-reasoning --tag "with_reasoning"
done
echo "Finished all runs for $MODEL (With Reasoning)."
