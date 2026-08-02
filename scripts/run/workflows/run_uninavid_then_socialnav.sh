#!/usr/bin/env bash
# Run UniNaVid indoor-exit first, then start SocialNav route-following from
# UniNaVid's final pose. This is a two-episode pose handoff smoke runner.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/out/runs/run_uninavid_then_socialnav}"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-${RUN_ROOT}/${RUN_TS}}"
UNINAVID_TAG="${UNINAVID_TAG:-01_uninavid_indoor_exit}"
SOCIALNAV_TAG="${SOCIALNAV_TAG:-02_socialnav_route_following}"

UNINAVID_MAX_STEPS="${UNINAVID_MAX_STEPS:-2000}"
SOCIALNAV_MAX_STEPS="${SOCIALNAV_MAX_STEPS:-11000}"
MAX_EPISODES="${MAX_EPISODES:-1}"

ISAAC_GPU="${ISAAC_GPU:-2}"
UNINAVID_PORT="${UNINAVID_PORT:-8020}"
SOCIALNAV_PORT="${SOCIALNAV_PORT:-8000}"
ISAAC_PYTHON="${ISAAC_PYTHON:-/home/ps/sources/isaacsim_6.0.0/python.sh}"
ISAAC_ROOT="$(cd "$(dirname "${ISAAC_PYTHON}")" && pwd)"
AUTO_START_SERVERS="${AUTO_START_SERVERS:-1}"
UNINAVID_GPU="${UNINAVID_GPU:-0}"
SOCIALNAV_GPU="${SOCIALNAV_GPU:-3}"
SERVER_READY_TIMEOUT_SEC="${SERVER_READY_TIMEOUT_SEC:-900}"
SERVER_HEALTH_INTERVAL_SEC="${SERVER_HEALTH_INTERVAL_SEC:-5}"
SERVER_LOG_DIR="${SERVER_LOG_DIR:-${RUN_DIR}/_server_logs}"

STARTED_SERVER_PIDS=()
STARTED_SERVER_GROUPS=()
STARTED_SERVER_NAMES=()
STARTED_SERVER_LOGS=()

mkdir -p "${RUN_DIR}"

auto_start_enabled() {
  case "${AUTO_START_SERVERS}" in
    1|true|TRUE|yes|YES|on|ON)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

service_ready() {
  local port="$1"
  curl -fsS --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1
}

wait_for_service() {
  local name="$1"
  local port="$2"
  local log_path="${3:-}"
  local start_ts
  start_ts="$(date +%s)"

  while true; do
    if service_ready "${port}"; then
      echo "[sequence] ${name} service ready at http://127.0.0.1:${port}/health"
      return 0
    fi

    local now_ts
    local elapsed
    now_ts="$(date +%s)"
    elapsed=$((now_ts - start_ts))
    if (( elapsed >= SERVER_READY_TIMEOUT_SEC )); then
      echo "[sequence] ${name} service not ready after ${SERVER_READY_TIMEOUT_SEC}s at http://127.0.0.1:${port}/health" >&2
      if [[ -n "${log_path}" && -f "${log_path}" ]]; then
        echo "[sequence] recent ${name} server log: ${log_path}" >&2
        tail -n 80 "${log_path}" >&2 || true
      fi
      return 1
    fi

    sleep "${SERVER_HEALTH_INTERVAL_SEC}"
  done
}

start_background_server() {
  local name="$1"
  local log_path="$2"
  shift 2

  mkdir -p "$(dirname "${log_path}")"
  local use_process_group=0
  if command -v setsid >/dev/null 2>&1; then
    setsid "$@" >"${log_path}" 2>&1 &
    use_process_group=1
  else
    "$@" >"${log_path}" 2>&1 &
  fi

  local pid="$!"
  STARTED_SERVER_PIDS+=("${pid}")
  STARTED_SERVER_GROUPS+=("${use_process_group}")
  STARTED_SERVER_NAMES+=("${name}")
  STARTED_SERVER_LOGS+=("${log_path}")
  echo "[sequence] started ${name} server: pid=${pid}, log=${log_path}"
}

cleanup_started_servers() {
  local status=$?
  if ((${#STARTED_SERVER_PIDS[@]} == 0)); then
    return "${status}"
  fi

  echo "[sequence] stopping servers started by this script..."

  local i
  for i in "${!STARTED_SERVER_PIDS[@]}"; do
    local pid="${STARTED_SERVER_PIDS[$i]}"
    local name="${STARTED_SERVER_NAMES[$i]}"
    local use_process_group="${STARTED_SERVER_GROUPS[$i]}"
    if ! kill -0 "${pid}" >/dev/null 2>&1; then
      continue
    fi

    echo "[sequence] stopping ${name} server pid=${pid}"
    if [[ "${use_process_group}" == "1" ]]; then
      kill -TERM "-${pid}" >/dev/null 2>&1 || true
    else
      kill -TERM "${pid}" >/dev/null 2>&1 || true
    fi
  done

  sleep 2
  for i in "${!STARTED_SERVER_PIDS[@]}"; do
    local pid="${STARTED_SERVER_PIDS[$i]}"
    local use_process_group="${STARTED_SERVER_GROUPS[$i]}"
    if ! kill -0 "${pid}" >/dev/null 2>&1; then
      continue
    fi
    if [[ "${use_process_group}" == "1" ]]; then
      kill -KILL "-${pid}" >/dev/null 2>&1 || true
    else
      kill -KILL "${pid}" >/dev/null 2>&1 || true
    fi
  done

  return "${status}"
}

trap cleanup_started_servers EXIT

ensure_uninavid_service() {
  if service_ready "${UNINAVID_PORT}"; then
    echo "[sequence] reuse UniNaVid service at http://127.0.0.1:${UNINAVID_PORT}/health"
    return 0
  fi

  if ! auto_start_enabled; then
    echo "[sequence] UniNaVid service not ready at http://127.0.0.1:${UNINAVID_PORT}/health" >&2
    echo "[sequence] start it with: bash scripts/services/start_uninavid_server.sh" >&2
    echo "[sequence] or run this workflow with AUTO_START_SERVERS=1" >&2
    exit 1
  fi

  local log_path="${SERVER_LOG_DIR}/uninavid_${UNINAVID_PORT}.log"
  start_background_server \
    "UniNaVid" \
    "${log_path}" \
    env UNINAVID_PORT="${UNINAVID_PORT}" UNINAVID_GPU="${UNINAVID_GPU}" \
    bash "${REPO_ROOT}/scripts/services/start_uninavid_server.sh"
  wait_for_service "UniNaVid" "${UNINAVID_PORT}" "${log_path}"
}

ensure_socialnav_service() {
  if service_ready "${SOCIALNAV_PORT}"; then
    echo "[sequence] reuse SocialNav service at http://127.0.0.1:${SOCIALNAV_PORT}/health"
    return 0
  fi

  if ! auto_start_enabled; then
    echo "[sequence] SocialNav service not ready at http://127.0.0.1:${SOCIALNAV_PORT}/health" >&2
    echo "[sequence] start it with: bash scripts/services/start_socialnav_server.sh" >&2
    echo "[sequence] or run this workflow with AUTO_START_SERVERS=1" >&2
    exit 1
  fi

  local log_path="${SERVER_LOG_DIR}/socialnav_${SOCIALNAV_PORT}.log"
  start_background_server \
    "SocialNav" \
    "${log_path}" \
    env SOCIALNAV_PORT="${SOCIALNAV_PORT}" SOCIALNAV_GPU="${SOCIALNAV_GPU}" \
    bash "${REPO_ROOT}/scripts/services/start_socialnav_server.sh"
  wait_for_service "SocialNav" "${SOCIALNAV_PORT}" "${log_path}"
}

latest_summary() {
  local tag="$1"
  python3 - "$RUN_DIR" "$tag" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
tag = sys.argv[2]
summaries = sorted(
    (root / tag).glob("*/summary.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
if not summaries:
    raise SystemExit(1)
print(summaries[0])
PY
}

summary_success() {
  local summary_path="$1"
  python3 - "$summary_path" <<'PY'
from pathlib import Path
import json
import sys

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
success = bool(summary.get("success_count", 0) == summary.get("num_episodes", 1))
if "success" in summary:
    success = bool(summary["success"])
print("true" if success else "false")
PY
}

print_summary_line() {
  local label="$1"
  local summary_path="$2"
  python3 - "$label" "$summary_path" <<'PY'
from pathlib import Path
import json
import sys

label = sys.argv[1]
path = Path(sys.argv[2])
summary = json.loads(path.read_text(encoding="utf-8"))
if "success_count" in summary:
    result = f"{summary.get('success_count')}/{summary.get('num_episodes')}"
else:
    result = str(summary.get("success", False))
failure = summary.get("failure_type", "none")
print(f"[sequence] {label}: success={result}, failure_type={failure}, summary={path}")
PY
}

extract_final_pose() {
  local summary_path="$1"
  python3 - "$summary_path" <<'PY'
from pathlib import Path
import json
import math
import sys


def pose_from_summary(summary):
    metadata = summary.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("final_pose"), dict):
        return metadata["final_pose"]
    for episode in summary.get("episodes", []) or []:
        metadata = episode.get("metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("final_pose"), dict):
            return metadata["final_pose"]
    return None


def trace_candidates(summary, summary_path):
    paths = []
    if isinstance(summary.get("trace_path"), str):
        paths.append(Path(summary["trace_path"]))
    for episode in summary.get("episodes", []) or []:
        if isinstance(episode.get("trace_path"), str):
            paths.append(Path(episode["trace_path"]))
    paths.append(summary_path.with_name("trace.jsonl"))
    for path in paths:
        if not path.is_absolute():
            path = (summary_path.parent / path).resolve()
        if path.exists():
            yield path


def pose_from_trace(trace_path):
    final_pose = None
    last_step = None
    last_skill_pose = None
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        typ = ev.get("event_type")
        data = ev.get("data", {})
        if typ == "episode_end" and isinstance(data.get("final_pose"), dict):
            final_pose = data["final_pose"]
        elif typ == "step_start":
            last_step = data
        elif typ == "skill_request" and isinstance(data.get("pose"), dict):
            last_skill_pose = data["pose"]
    if final_pose is not None:
        return final_pose
    if last_step is not None and isinstance(last_step.get("pose"), dict):
        pose = dict(last_step["pose"])
        metadata = last_step.get("metadata") if isinstance(last_step.get("metadata"), dict) else {}
        pose["z"] = metadata.get("z", pose.get("z", 1.5))
        return pose
    return last_skill_pose


summary_path = Path(sys.argv[1])
summary = json.loads(summary_path.read_text(encoding="utf-8"))
pose = pose_from_summary(summary)
if pose is None:
    for trace_path in trace_candidates(summary, summary_path):
        pose = pose_from_trace(trace_path)
        if pose is not None:
            break
if pose is None:
    raise SystemExit("could not find final_pose in summary or trace")

x = float(pose["x"])
y = float(pose["y"])
z = float(pose.get("z", 1.5))
if "yaw_deg" in pose:
    yaw_deg = float(pose["yaw_deg"])
else:
    yaw_deg = math.degrees(float(pose.get("yaw", 0.0)))
print(f"{x:.9f} {y:.9f} {z:.9f} {yaw_deg:.9f}")
PY
}

prepare_isaac_python_env() {
  if command -v conda >/dev/null 2>&1 && [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda deactivate
  fi

  if [[ -z "${ISAAC_REQUESTS:-}" ]]; then
    shopt -s nullglob
    local isaac_request_candidates=("${ISAAC_ROOT}"/extscache/omni.services.pip_archive-*/pip_prebundle)
    shopt -u nullglob
    ISAAC_REQUESTS="${isaac_request_candidates[0]:-}"
  fi
  if [[ -n "${ISAAC_REQUESTS}" && -d "${ISAAC_REQUESTS}" ]]; then
    export PYTHONPATH="${ISAAC_REQUESTS}:${REPO_ROOT}/src:${PYTHONPATH:-}"
  else
    export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
  fi
  export PYTHONDONTWRITEBYTECODE=1
}

echo "[sequence] output root: ${RUN_ROOT}"
echo "[sequence] run dir: ${RUN_DIR}"
echo "[sequence] step 1/2: UniNaVid indoor exit"
ensure_uninavid_service

OUT_DIR="${RUN_DIR}" \
TAG="${UNINAVID_TAG}" \
MAX_STEPS="${UNINAVID_MAX_STEPS}" \
MAX_EPISODES="${MAX_EPISODES}" \
ISAAC_GPU="${ISAAC_GPU}" \
UNINAVID_PORT="${UNINAVID_PORT}" \
ISAAC_PYTHON="${ISAAC_PYTHON}" \
bash "${REPO_ROOT}/scripts/run/single_policy/run_uninavid_indoor_exit.sh"

UNINAVID_SUMMARY="$(latest_summary "${UNINAVID_TAG}")"
print_summary_line "uninavid" "${UNINAVID_SUMMARY}"

if [[ "$(summary_success "${UNINAVID_SUMMARY}")" != "true" ]]; then
  echo "[sequence] UniNaVid did not succeed; skip SocialNav." >&2
  exit 1
fi

read -r FINAL_X FINAL_Y FINAL_Z FINAL_YAW_DEG < <(extract_final_pose "${UNINAVID_SUMMARY}")
echo "[sequence] handoff pose: x=${FINAL_X}, y=${FINAL_Y}, z=${FINAL_Z}, yaw_deg=${FINAL_YAW_DEG}"

echo "[sequence] step 2/2: SocialNav route following from UniNaVid final pose"
ensure_socialnav_service

prepare_isaac_python_env

"${ISAAC_PYTHON}" -u "${REPO_ROOT}/scripts/run/run_task.py" \
  --task "${REPO_ROOT}/configs/tasks/single_policy/skill_socialnav_route_following.yaml" \
  --out-dir "${RUN_DIR}/${SOCIALNAV_TAG}/$(date +%Y%m%d_%H%M%S)" \
  --max-steps "${SOCIALNAV_MAX_STEPS}" \
  --skill-server-url "http://127.0.0.1:${SOCIALNAV_PORT}" \
  --gpu "${ISAAC_GPU}" \
  --robot-spawn-pos "${FINAL_X}" "${FINAL_Y}" "${FINAL_Z}" \
  --robot-spawn-yaw "${FINAL_YAW_DEG}" \
  --ghost-camera-height "${FINAL_Z}"

SOCIALNAV_SUMMARY="$(latest_summary "${SOCIALNAV_TAG}")"
print_summary_line "socialnav" "${SOCIALNAV_SUMMARY}"

if [[ "$(summary_success "${SOCIALNAV_SUMMARY}")" != "true" ]]; then
  echo "[sequence] SocialNav did not succeed." >&2
  exit 1
fi

echo "[sequence] complete."
