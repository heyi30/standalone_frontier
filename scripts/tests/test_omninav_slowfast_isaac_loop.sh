#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ISAAC_PYTHON="${ISAAC_PYTHON:-/home/ps/sources/isaacsim_5.1.0/python.sh}"
ISAAC_REQUESTS="${ISAAC_REQUESTS:-/home/ps/sources/isaacsim_5.1.0/extscache/omni.services.pip_archive-0.16.0+107.0.3.lx64.cp311/pip_prebundle}"

if [[ -d "${ISAAC_REQUESTS}" ]]; then
  export PYTHONPATH="${ISAAC_REQUESTS}:${REPO_ROOT}/src:${PYTHONPATH:-}"
else
  export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
fi

exec "${ISAAC_PYTHON}" -u "${REPO_ROOT}/scripts/tests/test_omninav_slowfast_isaac_loop.py" "$@"
