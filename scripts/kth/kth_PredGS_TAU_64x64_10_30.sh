#!/usr/bin/env bash
# PredGS+TAU on KTH at 64x64, 10->30 frame setting (10 input,
# 20 future). Matches the protocol used by MCVD/STDiff/ExtDM/CVP/ARFree etc.
# so results are directly comparable with diffusion-based VP methods.
# Loss = (1 - alpha) * L1 + alpha * SSIM, alpha = 0.5 (same as our 128x128 KTH).
export CUDA_VISIBLE_DEVICES=0
EX_NAME="kth/PredGS_TAU_64x64_10_30"

python tools/train.py \
    --config_file configs/kth/PredGS_SimVP_64x64_10_30.py \
    --dataname kth \
    --data_root data \
    --res_dir exps \
    --batch_size 16 \
    --val_batch_size 16 \
    --epoch 100 \
    --overwrite \
    --lr 1e-3 \
    --alpha 0.5 \
    --opt adamw \
    --weight_decay 1e-2 \
    --deterministic \
    --auto_resume \
    --no_display_method_info \
    --ex_name "$EX_NAME"
