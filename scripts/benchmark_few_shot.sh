#!/usr/bin/env bash
# 1, 2 and 4 shots on the three datasets, mean of three support draws.
set -euo pipefail
cd "$(dirname "$0")/.."

MVTEC_PATH=${MVTEC_PATH:-datasets/mvtec_ad}
VISA_PATH=${VISA_PATH:-datasets/visa_1cls}
MVTEC2_PATH=${MVTEC2_PATH:-datasets/mvtec_ad_2}
MODEL_CKPT=${MODEL_CKPT:-weights/model.safetensors}

run() { python main.py --dataset_name "$1" --dataset_path "$2" --model_ckpt "$MODEL_CKPT" --k_shot 1 2 4 --seed 0 1 2; }
run mvtec_ad "$MVTEC_PATH"
run visa "$VISA_PATH"
run mvtec_ad2 "$MVTEC2_PATH"
