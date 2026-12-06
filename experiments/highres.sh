#!/usr/bin/env bash
# Queue behind experiment 05 on the same GPU and keep restartable states per size.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDNN_CONV_WSCAP_DBG=128
py=${STREETNVS_PYTHON:-.venv/bin/python}
work=experiments/work
exec 9>"$work/gpu.lock"
echo "Waiting for experiment 05"
flock -x 9
base=experiments/outputs/05_streetnvs_waymo-049_elevation-20m-10deg_198_832x480
[[ -s "$base/video.mp4" && -s experiments/previews/shallow.gif ]] || { echo "Experiment 05 has not finished."; exit 1; }

run_size() {
    local size=$1 start state window previous anchor
    local root=experiments/outputs/06_streetnvs_waymo-049_elevation-10m-10deg_198_$size
    local -a args
    export STREETNVS_EXPERIMENT_SIZE=$size
    for start in 80 117; do
        printf -v state '%s/state-low_drone-%s-%03d' "$work" "$size" "$start"
        printf -v window '%s/windows/%06d-%06d' "$root" "$start" "$((start+80))"
        args=()
        if (( start == 117 )); then
            printf -v anchor '%s/frames/%06d.png' "$previous" "$start"
            args=(--anchor "$anchor")
        fi
        if [[ ! -s "$state/condition.pt" ]]; then
            "$py" -m experiments.infer condition low_drone "$start" "${args[@]}" || return $?
        fi
        if [[ ! -s "$state/sample.pt" ]]; then
            "$py" -m experiments.infer denoise low_drone "$start" || return $?
        fi
        if [[ ! -s "$window/video.mp4" ]]; then
            "$py" -m experiments.infer decode low_drone "$start" || return $?
        fi
        previous=$window
    done
    "$py" -m experiments.outputs shallow
}
echo "Starting experiment 06 at 1024x576"
"$py" -m experiments.source_views experiments/outputs/06_streetnvs_waymo-049_elevation-10m-10deg_198_1024x576 0 197 --climb 80
prep=${STREETNVS_PREP_PYTHON:-$py}
"$prep" -m experiments.prepare low_drone --scene "${STREETNVS_SCENE:-../street_crafter/data/waymo/049}"
run_size 1024x576
echo "Experiment 06 complete. Queue finished."
