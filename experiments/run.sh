#!/usr/bin/env bash
# Run from the repo root. Preparation and inference can use separate Python environments.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDNN_CONV_WSCAP_DBG=128
py=${STREETNVS_PYTHON:-.venv/bin/python}
prep=${STREETNVS_PREP_PYTHON:-$py}
work=experiments/work
mkdir -p "$work"
exec 9>"$work/gpu.lock"
if [[ ${STREETNVS_WAIT:-0} == 1 ]]; then
    echo "Waiting for the active Waymo run to release the GPU"
    flock -x 9
else
    flock -n 9 || { echo "Another Waymo experiment is using the GPU" >&2; exit 1; }
fi

run_window() {
    local camera=$1 start=$2 number state output_root
    shift 2
    number=$(printf '%03d' "$start")
    state="$work/state-$camera-$number"
    case "$camera-$start" in
        lane-80) output_root=01_streetnvs_waymo-049_3m-left_matched-24_832x480 ;;
        orbit-*) output_root=04_streetnvs_waymo-049_ego-orbit-360_81_832x480 ;;
        shallow-*) output_root=05_streetnvs_waymo-049_elevation-20m-10deg_198_832x480 ;;
        bev-80) output_root=03_streetnvs_waymo-049_elevation_81_832x480 ;;
        *) output_root=02_streetnvs_waymo-049_lane-drive_198_832x480 ;;
    esac
    local folder
    folder=$(printf 'experiments/outputs/%s/windows/%06d-%06d' "$output_root" "$start" "$((start+80))")
    if [[ ! -f "$work/$camera-$number/ready" ]]; then
        "$prep" -m experiments.prepare "$camera" --scene "${STREETNVS_SCENE:-../street_crafter/data/waymo/049}"
    fi
    if [[ ! -s "$work/text.pt" ]]; then "$py" -m experiments.infer text "$camera" "$start"; fi
    if [[ ! -s "$state/condition.pt" ]]; then "$py" -m experiments.infer condition "$camera" "$start" "$@"; fi
    if [[ ! -s "$state/sample.pt" ]]; then "$py" -m experiments.infer denoise "$camera" "$start"; fi
    if [[ ! -s "$folder/video.mp4" ]]; then "$py" -m experiments.infer decode "$camera" "$start"; fi
}
case "${1:-all}" in pilot|long|drone|orbit|shallow|all) ;; *) exit 2;; esac
if [[ ${1:-all} == pilot || ${1:-all} == all || ${1:-all} == long ]]; then
    "$py" -m experiments.source_views experiments/outputs/01_streetnvs_waymo-049_3m-left_matched-24_832x480 100 123
    run_window lane 80
    "$py" -m experiments.outputs pilot
fi
if [[ ${1:-all} == long || ${1:-all} == all ]]; then
    "$py" -m experiments.source_views experiments/outputs/02_streetnvs_waymo-049_lane-drive_198_832x480 0 197
    run_window lane 0
    run_window lane 117 --anchor experiments/outputs/01_streetnvs_waymo-049_3m-left_matched-24_832x480/windows/000080-000160/frames/000117.png
    "$py" -m experiments.outputs long
fi
if [[ ${1:-all} == drone || ${1:-all} == all ]]; then
    "$py" -m experiments.source_views experiments/outputs/03_streetnvs_waymo-049_elevation_81_832x480 80 160 --climb 80
    run_window bev 80
    "$py" -m experiments.outputs drone
fi

if [[ ${1:-all} == orbit || ${1:-all} == all ]]; then
    orbit_root=experiments/outputs/04_streetnvs_waymo-049_ego-orbit-360_81_832x480
    "$py" -m experiments.source_views experiments/outputs/04_streetnvs_waymo-049_ego-orbit-360_81_832x480 80 160
    run_window orbit 0
    run_window orbit 80 --anchor "$orbit_root/windows/000000-000080/frames/000080.png"
    "$py" -m experiments.outputs orbit
fi

if [[ ${1:-all} == shallow || ${1:-all} == all ]]; then
    shallow_root=experiments/outputs/05_streetnvs_waymo-049_elevation-20m-10deg_198_832x480
    "$py" -m experiments.source_views experiments/outputs/05_streetnvs_waymo-049_elevation-20m-10deg_198_832x480 0 197 --climb 0
    run_window shallow 0
    run_window shallow 80 --anchor "$shallow_root/windows/000000-000080/frames/000080.png"
    run_window shallow 117 --anchor "$shallow_root/windows/000080-000160/frames/000117.png"
    "$py" -m experiments.outputs shallow
fi
