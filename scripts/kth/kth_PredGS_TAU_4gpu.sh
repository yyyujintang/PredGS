#!/usr/bin/env bash
PYTHON=${PYTHON:-"python"}
export NCCL_P2P_DISABLE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
EX_NAME="kth/PredGS_TAU_4gpu"

torchrun --standalone --nproc_per_node=4 \
    tools/train.py --dist \
    --config_file configs/kth/PredGS_SimVP.py \
    --dataname kth \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 4 \
    --val_batch_size 16 \
    --epoch 100 \
    --overwrite \
    --lr 1e-3 \
    --alpha 0.5 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  \
    --tb_dir logs_tb \
    --find_unused_parameters \
    --seed 42 --launcher="pytorch" 