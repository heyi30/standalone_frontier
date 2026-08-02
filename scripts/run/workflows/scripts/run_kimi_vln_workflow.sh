#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

ISAAC_PYTHON="${ISAAC_PYTHON:-/home/ps/sources/isaacsim_6.0.0/python.sh}"
ISAAC_ROOT="$(cd "$(dirname "${ISAAC_PYTHON}")" && pwd)"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/out/runs/kimi_vln_workflow}"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${RUN_ROOT}/${RUN_TS}}"
ISAAC_GPU="${ISAAC_GPU:-2}"
MAX_STEPS="${MAX_STEPS:-11000}"
KIMI_DECISION_DISTANCE_M="${KIMI_DECISION_DISTANCE_M:-3.0}"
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
echo "[kimi-vln] UniNaVid: http://127.0.0.1:${UNINAVID_PORT}"
echo "[kimi-vln] SocialNav: http://127.0.0.1:${SOCIALNAV_PORT}"
echo "[kimi-vln] OmniNav slow-fast: http://127.0.0.1:${OMNINAV_SLOWFAST_PORT}"
echo "[kimi-vln] Kimi model: ${KIMI_MODEL:-configs/agent/kimi.yaml default}"
echo "[kimi-vln] Kimi decision distance: ${KIMI_DECISION_DISTANCE_M}m"

START_NAME="${START_NAME:-unknown}"
GOAL_NAME="${GOAL_NAME:-unknown}"
REFS_JSON="${REFS_JSON:-${REPO_ROOT}/dataset/chagee/chagee_task_point_traj.json}"
SOCIAL_JSON="${SOCIAL_JSON:-${REPO_ROOT}/dataset/chagee/chagee_social.json}"

"${ISAAC_PYTHON}" -u "${REPO_ROOT}/scripts/run/workflows/python/run_kimi_vln_workflow.py" \
  --out-dir "${OUT_DIR}" \
  --max-steps "${MAX_STEPS}" \
  --kimi-decision-distance-m "${KIMI_DECISION_DISTANCE_M}" \
  --gpu "${ISAAC_GPU}" \
  --uninavid-url "http://127.0.0.1:${UNINAVID_PORT}" \
  --socialnav-url "http://127.0.0.1:${SOCIALNAV_PORT}" \
  --omninav-slowfast-url "http://127.0.0.1:${OMNINAV_SLOWFAST_PORT}" \
  --start-name "${START_NAME}" \
  --goal-name "${GOAL_NAME}" \
  --refs "${REFS_JSON}" \
  --social "${SOCIAL_JSON}"
