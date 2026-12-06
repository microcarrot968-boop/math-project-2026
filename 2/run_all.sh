#!/usr/bin/env bash
# Run the whole Project 2 pipeline in order.
# Usage (from anywhere):  bash 2/run_all.sh
#        quick summary:   bash 2/run_all.sh --quiet
set -eo pipefail

# Always run inside the folder that contains this script (2/)
cd "$(dirname "$0")"

# Use python3 if available, otherwise python
if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi

QUIET=0
[ "$1" = "--quiet" ] && QUIET=1

step() { echo; echo "=================================================="; echo "[$1] $2"; echo "=================================================="; }

# Run a command; in quiet mode show only the last N lines
run() {
    local n=$1; shift
    if [ $QUIET -eq 1 ]; then "$@" 2>&1 | tail -n "$n"; else "$@" 2>&1; fi
}

step 1 "Build the final dataset"
run 2 $PY make_dataset.py

step 2 "Exploratory data analysis"
run 1 $PY eda.py

step 3 "Train and test the 6 basic models"
for model in bayes_s1 bayes_s2 bayes_s3 bayes_uniform_s1 bayes_uniform_s2 bayes_uniform_s3; do
    echo "--- $model"
    run 3 $PY $model.py -t training.csv -u testing.csv
done

step 4 "Comparison graph of the 6 models"
run 1 $PY model_comparison.py

step 5 "Hyperparameter tuning (2021, 5-fold CV)"
run 10 $PY parameter_tuning.py

step 6 "Final evaluation of the selected model (2022)"
run 12 $PY final_evaluation.py

step 7 "Train and test the EM-trained Gaussian mixture model"
run 3 $PY bayes_gmm_s3.py -t training.csv -u testing.csv

step 8 "Tune k and draw EM graphs"
run 11 $PY gmm_tuning.py

echo
echo "All steps finished. Graphs and results are in:"
echo "  eda_results/  model_results/  tuning_results/  final_results/  gmm_results/  final_dataset/"