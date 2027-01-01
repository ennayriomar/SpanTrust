#!/usr/bin/env bash
# Each resolution alone, and the mean of the top 1 % of the map as image score.
set -euo pipefail
cd "$(dirname "$0")/.."

MVTEC_PATH=${MVTEC_PATH:-datasets/mvtec_ad}
VISA_PATH=${VISA_PATH:-datasets/visa_1cls}
MVTEC2_PATH=${MVTEC2_PATH:-datasets/mvtec_ad_2}
MODEL_CKPT=${MODEL_CKPT:-weights/model.safetensors}

run() {
    local out=$1; shift
    python main.py --dataset_name mvtec_ad --dataset_path "$MVTEC_PATH" --model_ckpt "$MODEL_CKPT" --outdir "$out" "$@"
    python main.py --dataset_name visa --dataset_path "$VISA_PATH" --model_ckpt "$MODEL_CKPT" --outdir "$out" "$@"
    python main.py --dataset_name mvtec_ad2 --dataset_path "$MVTEC2_PATH" --model_ckpt "$MODEL_CKPT" --outdir "$out" "$@"
}
run results/context --view context --image_score top1
run results/detail --view detail --image_score top1
run results/top1 --image_score top1
