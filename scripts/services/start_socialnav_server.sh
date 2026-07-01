#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

SOCIALNAV_ROOT="${SOCIALNAV_ROOT:-/home/ps/workspace/lwy/two_vln/SocialNav}"
SOCIALNAV_PORT="${SOCIALNAV_PORT:-8000}"
SOCIALNAV_GPU="${SOCIALNAV_GPU:-3}"
SOCIALNAV_DEVICE="${SOCIALNAV_DEVICE:-cuda:0}"
SOCIALNAV_MODEL_PATH="${SOCIALNAV_MODEL_PATH:-/mnt/sda/szj/navi_dataset/checkpoints/socialnav}"
SOCIALNAV_NUM_FLOW_STEPS="${SOCIALNAV_NUM_FLOW_STEPS:-5}"

cd "${SOCIALNAV_ROOT}"
CUDA_VISIBLE_DEVICES="${SOCIALNAV_GPU}" \
  DEVICE="${SOCIALNAV_DEVICE}" \
  PORT="${SOCIALNAV_PORT}" \
  MODEL_PATH="${SOCIALNAV_MODEL_PATH}" \
  NUM_FLOW_STEPS="${SOCIALNAV_NUM_FLOW_STEPS}" \
  bash scripts/start_social_server.sh
