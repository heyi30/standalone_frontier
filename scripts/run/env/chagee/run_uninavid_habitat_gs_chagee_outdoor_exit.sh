#!/bin/env bash
# UniNaVid-only indoor-to-outdoor exit test in Habitat-GS chagee.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
HABITAT_PYTHON="${HABITAT_PYTHON:-python3}"

UNINAVID_PORT="${UNINAVID_PORT:-8020}"
MAX_STEPS="${MAX_STEPS:-1000}"
MAX_EPISODES="${MAX_EPISODES:-1}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/out/runs}"
TAG="${TAG:-uninavid_habitat_gs_chagee_outdoor_exit}"
HABITAT_GPU="${HABITAT_GPU:-2}"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-${OUT_DIR}/${TAG}/${RUN_TS}}"

# Make sure UniNaVid service is reachable; caller is responsible for starting it.
if ! curl -fsS --max-time 2 "http://127.0.0.1:${UNINAVID_PORT}/health" >/dev/null 2>&1; then
  echo "[run] UniNaVid service not ready at http://127.0.0.1:${UNINAVID_PORT}/health" >&2
  echo "[run] start UniNaVid server on port ${UNINAVID_PORT} first" >&2
  exit 1
fi

if [[ "${MAX_EPISODES}" != "1" ]]; then
  echo "[run] MAX_EPISODES is ignored by native run_task.py; running one episode." >&2
fi

SCENE_PATH="${REPO_ROOT}/assets/scenes/habitat_gs/chagee/chagee_yup_fixed.gs.ply"
NAVMESH_PATH="${REPO_ROOT}/assets/scenes/habitat_gs/chagee/chagee_yup_fixed.navmesh"
[[ -f "${SCENE_PATH}" ]] || { echo "[run] scene not found: ${SCENE_PATH}" >&2; exit 1; }
[[ -f "${NAVMESH_PATH}" ]] || { echo "[run] navmesh not found: ${NAVMESH_PATH}" >&2; exit 1; }

mkdir -p "${RUN_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate szj_habitat_gs

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${HABITAT_GPU}"
export EGL_DEVICE_ID="${EGL_DEVICE_ID:-0}"

"${HABITAT_PYTHON}" -u "${REPO_ROOT}/scripts/run/run_task.py" \
  --task "${REPO_ROOT}/configs/tasks/single_policy/skill_uninavid_habitat_gs_chagee_outdoor_exit.yaml" \
  --out-dir "${RUN_DIR}" \
  --max-steps "${MAX_STEPS}" \
  --skill-server-url "http://127.0.0.1:${UNINAVID_PORT}" \
  --headless \
  --gpu 0
