#!/usr/bin/env bash
# Invoke from anywhere inside a Linux/WSL checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${STREETNVS_PYTHON:-.venv/bin/python}
raw=${STREETNVS_RAW_ROOT:-data/paper-raw}
cache=${STREETNVS_CACHE_ROOT:-data/paper-cache}
export STREETNVS_SCENE=${STREETNVS_SCENE:-../street_crafter/data/waymo/049}
unset STREETNVS_EXPERIMENT_SIZE STREETNVS_PAPER_EXPERIMENT STREETNVS_FRAME_COUNT
case "${1:-all}" in all|049|paper) ;; *) echo "Usage: bash experiments/reproduce.sh [all|049|paper]" >&2; exit 2 ;; esac
if [[ ${1:-all} != paper ]]; then
    comparison=../street_crafter/experiments/outputs/original-pretrained_waymo-049_author-3m-left_1024x576/frames
    for ((i=100; i<=123; i++)); do
        printf -v reference '%s/%06d.png' "$comparison" "$i"
        [[ -s $reference ]] || { echo "Missing StreetCrafter comparison image: $reference" >&2; exit 1; }
    done
    bash experiments/run.sh all
    bash experiments/highres.sh
    "$py" -m experiments.outputs lane-guides
    "$py" -m experiments.outputs drone-guides
    "$py" -m experiments.outputs shallow-guides
    "$py" -m experiments.drone_comparisons
    "$py" -m experiments.surround_video experiments/outputs/06_streetnvs_waymo-049_elevation-10m-10deg_198_1024x576 "$STREETNVS_SCENE" --climb 80
    "$py" -m experiments.verify_outputs 1 2 3 4 5 6
fi
if [[ ${1:-all} != 049 ]]; then
    "$py" -m experiments.fetch_paper "$raw"
    bash experiments/paper_schedule.sh "$raw" "$cache"
    "$py" -m experiments.verify_outputs 7 8 9
fi
