#!/usr/bin/env bash
# Long-horizon task: ExitNav(UniNaVid) -> OutdoorRoute(SocialNav) with Brain agent (Kimi provider) scheduling.
# Requires:
#   - UniNaVid HTTP server running on UNINAVID_SERVER_URL (default http://127.0.0.1:8020)
#   - SocialNav HTTP server running on SOCIALNAV_SERVER_URL (default http://127.0.0.1:8000)
#   - KIMI_API_KEY, KIMI_BASE_URL, KIMI_MODEL environment variables set
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

OUT_DIR="${OUT_DIR:-out/runs/i2o2i}"
UNINAVID_SERVER_URL="${UNINAVID_SERVER_URL:-http://127.0.0.1:8020}"
SOCIALNAV_SERVER_URL="${SOCIALNAV_SERVER_URL:-http://127.0.0.1:8000}"

echo "[i2o2i] I2O2I ExitNav -> OutdoorRoute (Brain agent - Kimi provider)"
echo "[i2o2i] UniNaVid server: ${UNINAVID_SERVER_URL}"
echo "[i2o2i] SocialNav server: ${SOCIALNAV_SERVER_URL}"
echo "[i2o2i] Kimi model: ${KIMI_MODEL:-not set}"
echo "[i2o2i] Output dir: ${OUT_DIR}"

if [[ -z "${KIMI_API_KEY:-}" || -z "${KIMI_BASE_URL:-}" || -z "${KIMI_MODEL:-}" ]]; then
    echo "[error] KIMI_API_KEY, KIMI_BASE_URL, KIMI_MODEL must be set" >&2
    exit 1
fi

# Health checks.
python3 - <<PY
import requests, sys
for name, url in [("UniNaVid", "${UNINAVID_SERVER_URL}/health"), ("SocialNav", "${SOCIALNAV_SERVER_URL}/health")]:
    try:
        r = requests.get(url, timeout=5)
        print(f"[health] {name}: {r.status_code} {r.json()}")
    except Exception as e:
        print(f"[error] Cannot reach {name} at {url}: {e}", file=sys.stderr)
        sys.exit(1)
PY

# Inject server URLs into the task config so the skill adapters use the
# same endpoints as the health checks above.
TASK_CFG_IN="${ROOT_DIR}/configs/tasks/workflows/i2o2i_exitnav_outdoorroute.yaml"
TASK_CFG_OUT="${OUT_DIR}/effective_task.yaml"
mkdir -p "${OUT_DIR}"
python3 - <<PY
import yaml, os
in_path = "${TASK_CFG_IN}"
out_path = "${TASK_CFG_OUT}"
with open(in_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg.setdefault("skills", {})
cfg["skills"]["uninavid"] = {"name": "uninavid", "server_url": "${UNINAVID_SERVER_URL}"}
cfg["skills"]["socialnav"] = {"name": "socialnav", "server_url": "${SOCIALNAV_SERVER_URL}"}
with open(out_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
print(f"[i2o2i] Wrote effective task config to {out_path}")
PY

PYTHONPATH="${ROOT_DIR}/src" python3 "${ROOT_DIR}/scripts/run/run_task.py" \
  --task "${TASK_CFG_OUT}" \
  --out-dir "${OUT_DIR}" \
  --max-steps 100

echo "[i2o2i] Done. See ${OUT_DIR}"
