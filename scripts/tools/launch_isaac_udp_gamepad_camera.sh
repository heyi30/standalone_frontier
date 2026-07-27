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

shopt -s nullglob
ISAAC_NVIDIA_LIB_DIRS=("${ISAAC_ROOT}"/extsDeprecated/omni.isaac.ml_archive/pip_prebundle/nvidia/*/lib)
shopt -u nullglob
for lib_dir in "${ISAAC_NVIDIA_LIB_DIRS[@]}"; do
  export LD_LIBRARY_PATH="${lib_dir}:${LD_LIBRARY_PATH:-}"
done

if [[ -n "${ISAAC_REQUESTS}" && -d "${ISAAC_REQUESTS}" ]]; then
  export PYTHONPATH="${ISAAC_REQUESTS}:${REPO_ROOT}/src:${PYTHONPATH:-}"
else
  export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
fi

exec "${ISAAC_PYTHON}" -u "${REPO_ROOT}/scripts/tools/launch_isaac_udp_gamepad_camera.py"
