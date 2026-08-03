#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

ISAAC_PYTHON="${ISAAC_PYTHON:-/home/ps/sources/isaacsim_6.0.0/python.sh}"
ISAAC_ROOT="$(cd "$(dirname "${ISAAC_PYTHON}")" && pwd)"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/out/runs/kimi_vln_workflow}"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${RUN_ROOT}/${RUN_TS}}"
ISAAC_GPU="${ISAAC_GPU:-2}"

# Workflow orchestration config. Scene/sim settings are read from
# configs/sim/isaac_3dgs.yaml; start/goal names are resolved using
# task_point_traj_json_path defined there.
WORKFLOW_CONFIG="${WORKFLOW_CONFIG:-${REPO_ROOT}/configs/tasks/workflows/i2i2i_full.yaml}"

UNINAVID_PORT="${UNINAVID_PORT:-8020}"
SOCIALNAV_PORT="${SOCIALNAV_PORT:-8000}"
OMNINAV_SLOWFAST_PORT="${OMNINAV_SLOWFAST_PORT:-8021}"

if [[ -z "${KIMI_API_KEY:-}" ]]; then
  echo "[kimi-vln] KIMI_API_KEY must be set" >&2
  exit 1
fi

if command -v conda >/dev/null 2>&1 && [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda deactivate
fi

if [[ -z "${ISAAC_REQUESTS:-}" ]]; then
  shopt -s nullglob
  ISAAC_REQUEST_CANDIDATES=("${ISAAC_ROOT}"/extscache/omni.services.pip_archive-*/pip_prebundle)
  shopt -u nullglob
  ISAAC_REQUESTS="${ISAAC_REQUEST_CANDIDATES[0]:-}"
fi
if [[ -n "${ISAAC_REQUESTS}" && -d "${ISAAC_REQUESTS}" ]]; then
  export PYTHONPATH="${ISAAC_REQUESTS}:${REPO_ROOT}/src:${PYTHONPATH:-}"
else
  export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
fi
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "${OUT_DIR}"

echo "[kimi-vln] output dir: ${OUT_DIR}"
echo "[kimi-vln] workflow config: ${WORKFLOW_CONFIG}"
echo "[kimi-vln] UniNaVid: http://127.0.0.1:${UNINAVID_PORT}"
echo "[kimi-vln] SocialNav: http://127.0.0.1:${SOCIALNAV_PORT}"
echo "[kimi-vln] OmniNav slow-fast: http://127.0.0.1:${OMNINAV_SLOWFAST_PORT}"

ARGS=(
  --config "${WORKFLOW_CONFIG}"
  --out-dir "${OUT_DIR}"
  --gpu "${ISAAC_GPU}"
  --uninavid-url "http://127.0.0.1:${UNINAVID_PORT}"
  --socialnav-url "http://127.0.0.1:${SOCIALNAV_PORT}"
  --omninav-slowfast-url "http://127.0.0.1:${OMNINAV_SLOWFAST_PORT}"
)

if [[ -n "${START_NAME:-}" ]]; then
  ARGS+=(--start-name "${START_NAME}")
fi
if [[ -n "${GOAL_NAME:-}" ]]; then
  ARGS+=(--goal-name "${GOAL_NAME}")
fi

"${ISAAC_PYTHON}" -u "${REPO_ROOT}/scripts/run/workflows/python/run_kimi_vln_workflow.py" "${ARGS[@]}"
