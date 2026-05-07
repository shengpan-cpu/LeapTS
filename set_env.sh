#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="leap_ts"
PYTHON_VERSION="3.9"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ_FILE="${SCRIPT_DIR}/requirements.txt"

if ! command -v conda &>/dev/null; then
  echo "[ERROR] conda not found. Please install Miniconda/Anaconda first." >&2
  exit 1
fi

if [[ ! -f "${REQ_FILE}" ]]; then
  echo "[ERROR] Missing requirements file: ${REQ_FILE}" >&2
  exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
  echo ">>> Conda env '${ENV_NAME}' already exists, skipping creation."
else
  echo ">>> Creating conda env '${ENV_NAME}' (Python ${PYTHON_VERSION}) ..."
  conda create -n "${ENV_NAME}" python="${PYTHON_VERSION}" -y
fi

conda activate "${ENV_NAME}"
echo ">>> Activated env '${ENV_NAME}' ($(python --version))"

export LEAP_TS_ROOT="${SCRIPT_DIR}"
export DATA_ROOT="${DATA_ROOT:-${LEAP_TS_ROOT}/dataset}"
export LOG_ROOT="${LOG_ROOT:-${LEAP_TS_ROOT}/logs}"
export RESULT_ROOT="${RESULT_ROOT:-${LEAP_TS_ROOT}/results}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export PYTHON="${PYTHON:-python}"

mkdir -p "${DATA_ROOT}" "${LOG_ROOT}" "${RESULT_ROOT}"

echo ">>> Installing dependencies from ${REQ_FILE} ..."
pip install -r "${REQ_FILE}"

echo ">>> Done. Environment '${ENV_NAME}' is ready."
conda activate leap_ts
