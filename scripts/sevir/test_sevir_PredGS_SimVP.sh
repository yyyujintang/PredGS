#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

EX_NAME="sevir/PredGS_SimVP"

python tools/test.py \
    --config_file configs/sevir/PredGS_SimVP.py \
    --dataname sevir \
    --data_root data \
    --res_dir work_dirs \
    --val_batch_size 16 \
    --test \
    --ex_name "$EX_NAME"
