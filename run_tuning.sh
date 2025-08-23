#!/bin/bash

# Script to run comprehensive hyperparameter tuning
# Usage: ./run_tuning.sh [options]

echo "============================================"
echo "Multi-Label Job Classification Tuning"
echo "============================================"
echo ""

# Create results directory with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="tuning_results"

echo "Results will be saved to: ${RESULTS_DIR}"
echo ""

# Default: Run all experiments
# To run a subset, use: python comprehensive_tuning.py --max-experiments 10
# To skip phases, use: python comprehensive_tuning.py --skip-phases phase1 phase2

# Check if custom arguments provided
if [ $# -eq 0 ]; then
    echo "Running ALL experiment configurations..."
    echo "This will take several hours. Press Ctrl+C to cancel."
    echo ""
    sleep 3
    python comprehensive_tuning.py --output-dir "${RESULTS_DIR}"
else
    echo "Running with custom arguments: $@"
    python comprehensive_tuning.py --output-dir "${RESULTS_DIR}" "$@"
fi

echo ""
echo "Tuning complete! Check ${RESULTS_DIR}/summary.txt for results."