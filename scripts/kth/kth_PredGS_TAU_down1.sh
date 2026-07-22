#!/usr/bin/env bash
# PredGS+TAU on KTH, downsample_rate=1 (128x128 features).
# Downsample-rate sensitivity sweep.
# Single-GPU bs=2 (down from bs=4 which OOMed on V100 -- the renderer line
# predgs_modules.py:323 allocates [P=B*T*N, H, W, 2] which at 4*30*400 hits
# ~31 GiB single-tensor on V100. bs=2 halves P and fits comfortably.
# Effective batch=2 vs 4-GPU bs=4x4=16 for the existing down=2/down=8 runs;
# Loss = (1 - alpha) * L1 + alpha * SSIM, alpha = 0.5.
export CUDA_VISIBLE_DEVICES=0
EX_NAME="kth/PredGS_TAU_down1"

python tools/train.py \
    --config_file configs/kth/PredGS_SimVP_down1.py \
    --dataname kth \
    --data_root data \
    --res_dir exps \
    --batch_size 2 \
    --val_batch_size 8 \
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
