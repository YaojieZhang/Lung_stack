#!/usr/bin/env bash
# Run from any directory. The five IDs refer to GPUs visible to the launching host.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${PAN_BLAS_THREADS:-2}"
regpy="${PAN_REGISTRY_PYTHON:-/data/home/zhangyaojie/miniconda3/envs/scanpy/bin/python}"
trainpy="${PAN_TRAIN_PYTHON:-/data/home/zhangyaojie/miniconda3/envs/Stella/bin/python}"
tasks=(pre_tumor pre_pbmc post_tumor post_t post_immune_t)
IFS=, read -ra gpu <<< "${PAN_GPU_IDS:-0,1,2,3,4}"
mode="${1:-run}"
[[ "$mode" == prepare || "$mode" == run ]] || { echo "Use prepare or run" >&2; exit 2; }
if [[ "$mode" == run ]]; then
    [[ "${#gpu[@]}" == 5 && "$(printf '%s\n' "${gpu[@]}" | sort -u | wc -l)" == 5 ]] || { echo "Provide 5 distinct GPU IDs" >&2; exit 2; }
    for id in "${gpu[@]}"; do
        CUDA_VISIBLE_DEVICES="$id" "$trainpy" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1, "Selected GPU unavailable"'
    done
fi
for task in "${tasks[@]}"; do
    "$regpy" -m stack.classifier.pan_train prepare --config "configs/classifier/pan_ici/$task.yaml"
done
[[ "$mode" == run ]] || exit 0
logs="outputs/classifier/pan_ici_v3/logs/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$logs"
pids=()
for i in "${!tasks[@]}"; do
    task="${tasks[$i]}"
    CUDA_VISIBLE_DEVICES="${gpu[$i]}" "$trainpy" -u -m stack.classifier.pan_train train \
        --config "configs/classifier/pan_ici/$task.yaml" >"$logs/$task.log" 2>&1 &
    pids+=("$!")
done
echo "Five workers started. Logs: $logs"
status=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then echo "Failed: ${tasks[$i]}, see $logs" >&2; status=1; fi
done
exit "$status"
