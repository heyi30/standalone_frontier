#!/usr/bin/env bash
# Short IsaacSim smoke test for a single skill.
# Usage: bash scripts/tests/test_skill_isaacsim_short.sh <socialnav|uninavid>
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ISAAC_PYTHON="${ISAAC_PYTHON:-/home/ps/sources/isaacsim_5.1.0/python.sh}"

SKILL="${1:-socialnav}"
MAX_STEPS="${MAX_STEPS:-10}"

if [[ "${SKILL}" == "socialnav" ]]; then
  TASK="${REPO_ROOT}/configs/tasks/single_policy/skill_socialnav_route_following.yaml"
  PORT=8000
elif [[ "${SKILL}" == "uninavid" ]]; then
  TASK="${REPO_ROOT}/configs/tasks/single_policy/skill_uninavid_exitnav.yaml"
  PORT=8020
else
  echo "[test] unknown skill: ${SKILL}" >&2
  exit 1
fi

if ! curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[test] ${SKILL} service not ready at port ${PORT}" >&2
  exit 1
fi

ISAAC_REQUESTS="/home/ps/sources/isaacsim_5.1.0/extscache/omni.services.pip_archive-0.16.0+107.0.3.lx64.cp311/pip_prebundle"
export PYTHONPATH="${ISAAC_REQUESTS}:${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1

OUT_DIR="${REPO_ROOT}/out/tests/${SKILL}_isaacsim_short"
mkdir -p "${OUT_DIR}"

"${ISAAC_PYTHON}" -u "${REPO_ROOT}/scripts/run/run_task.py" \
  --task "${TASK}" \
  --out-dir "${OUT_DIR}" \
  --max-steps "${MAX_STEPS}"
