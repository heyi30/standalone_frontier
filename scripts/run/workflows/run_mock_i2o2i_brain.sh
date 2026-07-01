#!/usr/bin/env bash
# Mock end-to-end I2O2I brain loop with floor transition.
# Uses mock skills and a 2D mock simulator; no external services required.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

OUT_DIR="${OUT_DIR:-out/runs/mock}"
MAX_STEPS="${MAX_STEPS:-250}"

echo "[mock brain] Mock I2O2I brain loop (floor_transition -> exit_nav -> outdoor_route)"
echo "[mock brain] Output dir: ${OUT_DIR}"

PYTHONPATH="${ROOT_DIR}/src" python3 "${ROOT_DIR}/scripts/run/run_task.py" \
  --task "${ROOT_DIR}/configs/tasks/workflows/mock_i2o2i_brain_floor_transition.yaml" \
  --mock \
  --out-dir "${OUT_DIR}" \
  --max-steps "${MAX_STEPS}"

echo "[mock brain] Done. See ${OUT_DIR}"
