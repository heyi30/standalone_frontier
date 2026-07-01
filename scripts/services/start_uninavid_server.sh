#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

UNINAVID_ROOT="${UNINAVID_ROOT:-/home/ps/workspace/lwy/two_vln/Uni-NaVid}"
UNINAVID_PORT="${UNINAVID_PORT:-8020}"
UNINAVID_GPU="${UNINAVID_GPU:-0}"
UNINAVID_MODEL_PATH="${UNINAVID_MODEL_PATH:-/mnt/sda/szj/navi_dataset/checkpoints/Uni-NaVid/uninavid-7b-full-224-video-fps-1-grid-2}"
UNINAVID_PYTHON_BIN="${UNINAVID_PYTHON_BIN:-/home/ps/workspace/ll/env/miniforge3/envs/navid_eval/bin/python}"

cd "${UNINAVID_ROOT}"
export CUDA_VISIBLE_DEVICES="${UNINAVID_GPU}"
exec "${UNINAVID_PYTHON_BIN}" server/server.py \
  --port "${UNINAVID_PORT}" \
  --model-path "${UNINAVID_MODEL_PATH}"
