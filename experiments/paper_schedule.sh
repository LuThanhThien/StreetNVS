#!/usr/bin/env bash
# Prepare every camera preview before starting the serial LiDAR/inference queue.
set -euo pipefail
raw=${1:?Usage: bash experiments/paper_schedule.sh RAW_ROOT CACHE_ROOT}
cache=${2:?Supply a cache directory for cameras and processed Waymo scenes}
py=${STREETNVS_PYTHON:-.venv/bin/python}
data_py=${STREETNVS_DATA_PYTHON:-.venv-data/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
mkdir -p "$cache"
exec 8>"$cache/paper-queue.lock"
flock -n 8 || { echo "Paper-scene queue already running in $cache" >&2; exit 1; }
for number in 7 8 9; do
    "$data_py" -m experiments.paper_inputs "$raw" "$cache/preview" "$number"
done
"$py" -m experiments.paper_queue preview "$cache/preview"
echo "All three five-camera reference videos are ready."
for number in 7 8 9; do
    echo "Preparing experiment $number"
    "$data_py" -m experiments.paper_lidar "$raw" "$cache/processed" "$number"
    "$py" -m experiments.paper_queue run "$cache/processed" "$number"
done
