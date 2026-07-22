#!/usr/bin/env bash
# TAU + L2 + reg on KTH (128x128, 10->20). Apples-to-apples baseline
# for the Q2 TWE comparison vs PredGS+TAU (already in eval_kth_predgs.json).
# Single-GPU bs=4 (paper used 4x4=16 effective; bs=4 is the per-GPU value).
export CUDA_VISIBLE_DEVICES=0
EX_NAME="kth/TAU_L2reg"

python tools/train.py \
    --config_file configs/kth/TAU.py \
    --dataname kth \
    --data_root data \
    --res_dir exps \
    --batch_size 4 \
    --val_batch_size 8 \
    --epoch 100 \
    --overwrite \
    --alpha 0.1 \
    --lr 1e-3 \
    --opt adamw \
    --weight_decay 1e-2 \
    --deterministic \
    --auto_resume \
    --no_display_method_info \
    --ex_name "$EX_NAME"
