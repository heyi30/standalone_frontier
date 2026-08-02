#!/usr/bin/env bash
# Short IsaacSim smoke test for a single skill.
# Usage: bash scripts/tests/test_skill_isaacsim_short.sh <socialnav|uninavid>
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ISAAC_PYTHON="${ISAAC_PYTHON:-/home/ps/sources/isaacsim_6.0.0/python.sh}"
ISAAC_ROOT="$(cd "$(dirname "${ISAAC_PYTHON}")" && pwd)"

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

OUT_DIR="${REPO_ROOT}/out/tests/${SKILL}_isaacsim_short"
mkdir -p "${OUT_DIR}"

"${ISAAC_PYTHON}" -u "${REPO_ROOT}/scripts/run/run_task.py" \
  --task "${TASK}" \
  --out-dir "${OUT_DIR}" \
  --max-steps "${MAX_STEPS}"
