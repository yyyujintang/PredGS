#!/usr/bin/env bash
# E7 (a) -- PredGS+TAU on KTH 64x64, 10->30, down=2 (feature 32x32), ks=31.
# For comparison with diffusion-based video prediction methods.
export CUDA_VISIBLE_DEVICES=0
EX_NAME="kth/PredGS_TAU_64x64_down2_ks31"

python tools/train.py \
    --config_file configs/kth/PredGS_SimVP_64x64_down2_ks31.py \
    --dataname kth_64x64 \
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
