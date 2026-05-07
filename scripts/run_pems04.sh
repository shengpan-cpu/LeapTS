#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"

LOCAL_DATA_DIR="${DATA_ROOT:-${PACKAGE_ROOT}/dataset}"
DATA_PATH="${LOCAL_DATA_DIR}/PEMS04.npz"

SEQ_LEN=96
BATCH_SIZE=256
PRED_LENS=(24 36 48)
NUM_CLUSTERS=5

if [[ ! -f "${DATA_PATH}" ]]; then
  echo "[ERROR] Missing data file: '${DATA_PATH}'." >&2
  exit 1
fi

echo "Using data file: ${DATA_PATH}"

for pred_len in "${PRED_LENS[@]}"; do
  echo ">>> LeapTS | dataset=PEMS04 seq_len=${SEQ_LEN} pred_len=${pred_len} clusters=${NUM_CLUSTERS}"
  "${PYTHON_BIN}" -u "${PACKAGE_ROOT}/exp/train.py" \
    --data_path "${DATA_PATH}" \
    --output_dir "${RESULT_ROOT:-${PACKAGE_ROOT}/results}" \
    --log_dir "${LOG_ROOT:-${PACKAGE_ROOT}/logs}" \
    --seq_len "${SEQ_LEN}" \
    --pred_len "${pred_len}" \
    --batch_size "${BATCH_SIZE}" \
    --lr 2.5e-4 \
    --controller_hidden_dim 256 \
    --controller_layers 2 \
    --head_hidden_dim 256 \
    --head_mlp_layers 2 \
    --num_clusters "${NUM_CLUSTERS}" \
    --freq "5min"
  echo
  sleep 2
done
