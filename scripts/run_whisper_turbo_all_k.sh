#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/data/users/zihan/code/PhonoCommand"
PYTHON="/data/users/zihan/conda-envs/phonocommand/bin/python"
MODEL="large-v3-turbo"
MODEL_SLUG="large_v3_turbo"
DEVICE="cuda"
COMPUTE_TYPE="float16"
K_VALUES=(200)

cd "$PROJECT_ROOT"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Python not found: $PYTHON"
    exit 1
fi

for K in "${K_VALUES[@]}"; do
    COMMANDS_FILE="outputs/fsc/command_banks/k_${K}/commands.json"

    if [[ ! -f "$COMMANDS_FILE" ]]; then
        echo "ERROR: Missing command bank: $COMMANDS_FILE"
        echo "Run scripts/run_phonocommand_all_k.sh first."
        exit 1
    fi
done

mkdir -p outputs/fsc/logs
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="outputs/fsc/logs/whisper_turbo_all_k_${TIMESTAMP}.log"

exec > >(tee -a "$LOG_FILE") 2>&1

trap 'echo "ERROR at line $LINENO: $BASH_COMMAND"' ERR

echo "=================================================="
echo "Whisper large-v3-turbo full experiment"
echo "Started: $(date)"
echo "Python: $PYTHON"
echo "Device: $DEVICE"
echo "Compute type: $COMPUTE_TYPE"
echo "K values: ${K_VALUES[*]}"
echo "Log: $LOG_FILE"
echo "=================================================="

for K in "${K_VALUES[@]}"; do
    echo
    echo "=================================================="
    echo "Whisper large-v3-turbo: K=$K"
    echo "Started: $(date)"
    echo "=================================================="

    "$PYTHON" -u scripts/asr_fsc_experiment.py score-valid \
        --model "$MODEL" \
        --k "$K" \
        --device "$DEVICE" \
        --compute-type "$COMPUTE_TYPE"

    "$PYTHON" -u scripts/asr_fsc_experiment.py calibrate \
        --model "$MODEL" \
        --k "$K" \
        --device "$DEVICE" \
        --compute-type "$COMPUTE_TYPE" \
        --max-unknown-far 0.05 \
        --max-known-false-execution 0.05

    "$PYTHON" -u scripts/asr_fsc_experiment.py evaluate-test \
        --model "$MODEL" \
        --k "$K" \
        --device "$DEVICE" \
        --compute-type "$COMPUTE_TYPE"

    RUNTIME_SLUG="${DEVICE,,}_${COMPUTE_TYPE,,}"
    METRICS_FILE="outputs/fsc/asr/${MODEL_SLUG}/${RUNTIME_SLUG}/k_${K}/test_metrics.json"

    if [[ ! -f "$METRICS_FILE" ]]; then
        echo "ERROR: Missing result: $METRICS_FILE"
        exit 1
    fi

    echo "Completed Whisper large-v3-turbo K=$K at $(date)"
    echo "Result: $METRICS_FILE"
done

echo
echo "=================================================="
echo "All Whisper large-v3-turbo experiments completed"
echo "Finished: $(date)"
echo "Log: $LOG_FILE"
echo "=================================================="
