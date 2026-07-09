#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate szj_habitat_gs

cd "${REPO_ROOT}"
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export QT_QPA_PLATFORM=xcb

exec python3 -u "${REPO_ROOT}/scripts/tools/launch_habitat_gs_keyboard_camera.py" "$@"
