#!/usr/bin/env bash
# OmniNav-only indoor exit test (mirrors UniNaVid indoor exit).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ISAAC_PYTHON="${ISAAC_PYTHON:-/home/ps/sources/isaacsim_6.0.0/python.sh}"
ISAAC_ROOT="$(cd "$(dirname "${ISAAC_PYTHON}")" && pwd)"

OMNINAV_PORT="${OMNINAV_PORT:-8010}"
MAX_STEPS="${MAX_STEPS:-2000}"
MAX_EPISODES="${MAX_EPISODES:-1}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/out/runs}"
TAG="${TAG:-omninav_indoor_exit}"
ISAAC_GPU="${ISAAC_GPU:-2}"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-${OUT_DIR}/${TAG}/${RUN_TS}}"

# Make sure OmniNav service is reachable; caller is responsible for starting it.
if ! curl -fsS --max-time 2 "http://127.0.0.1:${OMNINAV_PORT}/health" >/dev/null 2>&1; then
  echo "[run] OmniNav service not ready at http://127.0.0.1:${OMNINAV_PORT}/health" >&2
  echo "[run] start OmniNav server on port ${OMNINAV_PORT} first" >&2
  exit 1
fi

if [[ "${MAX_EPISODES}" != "1" ]]; then
  echo "[run] MAX_EPISODES is ignored by native run_task.py; running one episode." >&2
fi

mkdir -p "${RUN_DIR}"

# IsaacSim python.sh warns when a conda env is active.
if command -v conda >/dev/null 2>&1 && [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda deactivate
fi

# IsaacSim ships a real requests wheel inside omni.services.pip_archive; put it first
# to avoid the empty namespace package under omni.pip.cloud/pip_prebundle.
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

"${ISAAC_PYTHON}" -u "${REPO_ROOT}/scripts/run/run_task.py" \
  --task "${REPO_ROOT}/configs/tasks/single_policy/skill_omninav_indoor_exit.yaml" \
  --out-dir "${RUN_DIR}" \
  --max-steps "${MAX_STEPS}" \
  --skill-server-url "http://127.0.0.1:${OMNINAV_PORT}" \
  --headless \
  --gpu "${ISAAC_GPU}"
