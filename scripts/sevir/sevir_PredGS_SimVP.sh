#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

EX_NAME="sevir/PredGS_SimVP"

# Data stored in lab storage; create symlink if needed:
#   ln -s /path/to/sevir_data data/sevir

python tools/train.py \
    --config_file configs/sevir/PredGS_SimVP.py \
    --dataname sevir \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --val_batch_size 16 \
    --epoch 20 \
    --lr 1e-3 \
    --overwrite \
    --alpha 0.5 \
    --sched cosine \
    --warmup_epoch 2 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME" \
    --tb_dir logs_tb
