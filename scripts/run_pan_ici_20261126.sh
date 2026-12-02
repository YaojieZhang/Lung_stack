#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${PAN_BLAS_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
regpy="${PAN_REGISTRY_PYTHON:-/data/home/zhangyaojie/miniconda3/envs/scanpy/bin/python}"
trainpy="${PAN_TRAIN_PYTHON:-/data/home/zhangyaojie/miniconda3/envs/Stella/bin/python}"
mode="${1:-run}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  prepare) exec "$regpy" -u -m stack.classifier.pan_prepare "$@" ;;
  smoke)
    "$trainpy" -m pytest -q tests/test_classifier_pan_loco.py tests/test_pan_ssl_20261126.py
    export CUDA_VISIBLE_DEVICES="${PAN_GPU_IDS:-7}"
    exec "$trainpy" -u -m stack.classifier.pan_smoke "$@" ;;
  run) exec "$trainpy" -u -m stack.classifier.pan_launch "$@" ;;
  *) echo "Use prepare, smoke or run" >&2; exit 2 ;;
esac
