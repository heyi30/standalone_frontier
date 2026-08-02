#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ISAAC_PYTHON="${ISAAC_PYTHON:-/home/ps/sources/isaacsim_6.0.0/python.sh}"
ISAAC_ROOT="$(cd "$(dirname "${ISAAC_PYTHON}")" && pwd)"
if [[ -z "${ISAAC_REQUESTS:-}" ]]; then
  shopt -s nullglob
  ISAAC_REQUEST_CANDIDATES=("${ISAAC_ROOT}"/extscache/omni.services.pip_archive-*/pip_prebundle)
  shopt -u nullglob
  ISAAC_REQUESTS="${ISAAC_REQUEST_CANDIDATES[0]:-}"
fi

# IsaacSim python.sh warns when a conda env is active.
if command -v conda >/dev/null 2>&1 && [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda deactivate
fi

if [[ -d "${ISAAC_REQUESTS}" ]]; then
  export PYTHONPATH="${ISAAC_REQUESTS}:${REPO_ROOT}/src:${PYTHONPATH:-}"
else
  export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
fi
export PYTHONDONTWRITEBYTECODE=1

exec "${ISAAC_PYTHON}" -u "${REPO_ROOT}/scripts/tools/launch_isaac_keyboard_camera.py" "$@"
