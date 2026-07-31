#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/data/users/zihan/code/PhonoCommand"
PYTHON="/data/users/zihan/conda-envs/phonocommand/bin/python"
K_VALUES=(4 8 16 24)
DEVICE="cpu"

cd "$PROJECT_ROOT"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Python not found: $PYTHON"
    exit 1
fi

mkdir -p outputs/fsc/logs
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="outputs/fsc/logs/phonocommand_cpu_all_k_${TIMESTAMP}.log"

exec > >(tee -a "$LOG_FILE") 2>&1

trap 'echo "ERROR at line $LINENO: $BASH_COMMAND"' ERR

echo "=================================================="
echo "PhonoCommand CPU full experiment"
echo "Started: $(date)"
echo "Python: $PYTHON"
echo "Device: $DEVICE"
echo "K values: ${K_VALUES[*]}"
echo "Log: $LOG_FILE"
echo "=================================================="

for K in "${K_VALUES[@]}"; do
    echo
    echo "=================================================="
    echo "PhonoCommand CPU: K=$K"
    echo "Started: $(date)"
    echo "=================================================="

    "$PYTHON" -u scripts/fsc_experiment.py score-valid \
        --k "$K" \
        --device "$DEVICE"

    "$PYTHON" -u scripts/fsc_experiment.py calibrate \
        --k "$K" \
        --device "$DEVICE" \
        --max-unknown-far 0.01 \
        --max-known-false-execution 0.01

    "$PYTHON" -u scripts/fsc_experiment.py evaluate-test \
        --k "$K" \
        --device "$DEVICE"

    METRICS_FILE="outputs/fsc/phonocommand/${DEVICE}/k_${K}/test_metrics.json"

    if [[ ! -f "$METRICS_FILE" ]]; then
        echo "ERROR: Missing result: $METRICS_FILE"
        exit 1
    fi

    echo "Completed PhonoCommand CPU K=$K at $(date)"
    echo "Result: $METRICS_FILE"
done

echo
echo "=================================================="
echo "All PhonoCommand CPU experiments completed"
echo "Finished: $(date)"
echo "Log: $LOG_FILE"
echo "=================================================="
