#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/data/users/zihan/code/PhonoCommand"
PYTHON="/data/users/zihan/conda-envs/phonocommand/bin/python"

PHONO_DEVICE="cuda"
K_VALUES=(200)

CONFIGS=(
#   "large-v3-turbo|cuda|float16"
    "small.en|cuda|int8"
)

cd "$PROJECT_ROOT"

mkdir -p outputs/fsc/logs
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="outputs/fsc/logs/hybrid_all_k_${TIMESTAMP}.log"

exec > >(tee -a "$LOG_FILE") 2>&1
trap 'echo "ERROR at line $LINENO: $BASH_COMMAND"' ERR

echo "Hybrid experiments started: $(date)"
echo "Log: $LOG_FILE"

for CONFIG in "${CONFIGS[@]}"; do
    IFS='|' read -r ASR_MODEL ASR_DEVICE ASR_COMPUTE_TYPE <<< "$CONFIG"

    MODEL_SLUG="$(
        "$PYTHON" - "$ASR_MODEL" <<'PY'
import re
import sys

name = sys.argv[1].lower()
print(re.sub(r"[^a-z0-9]+", "_", name).strip("_"))
PY
    )"

    for K in "${K_VALUES[@]}"; do
        PHONO_THRESH="outputs/fsc/phonocommand/${PHONO_DEVICE}/k_${K}/thresholds.json"
        ASR_THRESH="outputs/fsc/asr/${MODEL_SLUG}/${ASR_DEVICE}_${ASR_COMPUTE_TYPE}/k_${K}/thresholds.json"

        [[ -f "$PHONO_THRESH" ]] || {
            echo "Missing: $PHONO_THRESH"
            exit 1
        }

        [[ -f "$ASR_THRESH" ]] || {
            echo "Missing: $ASR_THRESH"
            exit 1
        }

        echo
        echo "=============================================="
        echo "K=$K"
        echo "PhonoCommand: $PHONO_DEVICE"
        echo "ASR: $ASR_MODEL / $ASR_DEVICE / $ASR_COMPUTE_TYPE"
        echo "Started: $(date)"
        echo "=============================================="

        "$PYTHON" -u scripts/hybrid_fsc_experiment.py \
            --k "$K" \
            --phono-device "$PHONO_DEVICE" \
            --asr-model "$ASR_MODEL" \
            --asr-device "$ASR_DEVICE" \
            --asr-compute-type "$ASR_COMPUTE_TYPE"

        RESULT_DIR="outputs/fsc/hybrid/${PHONO_DEVICE}__${MODEL_SLUG}__${ASR_DEVICE}_${ASR_COMPUTE_TYPE}/k_${K}"

        [[ -f "$RESULT_DIR/test_scores.csv" ]] || {
            echo "Missing test scores: $RESULT_DIR/test_scores.csv"
            exit 1
        }

        [[ -f "$RESULT_DIR/test_metrics.json" ]] || {
            echo "Missing metrics: $RESULT_DIR/test_metrics.json"
            exit 1
        }

        echo "Completed: $RESULT_DIR"
    done
done

echo
echo "All hybrid experiments completed: $(date)"
echo "Log: $LOG_FILE"
