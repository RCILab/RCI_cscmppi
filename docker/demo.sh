#!/bin/bash
# Paper-size trials for the cases of Table II and Environment 2, two processes in parallel, then the scores.
# FIRST/LAST select seeds; CASES and OUT_DIR can be set from outside.
set -euo pipefail
export OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
FIRST="${FIRST:-0}"
LAST="${LAST:-19}"
CASES="${CASES:-env1_csc_20 env1_csc_50 env1_csc_300 env1_std_20 env1_std_50 env1_std_300 env1_free_300 env2_csc_300 env2_nodb_300}"
echo "$CASES" | tr ' ' '\n' | xargs -P 2 -I{} python /app/docker/run_trials.py {} "$FIRST" "$LAST"
python /app/docker/evaluate.py "$OUT_DIR"
