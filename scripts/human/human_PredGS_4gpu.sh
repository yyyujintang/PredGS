#!/usr/bin/env bash
PYTHON=${PYTHON:-"python"}
# export NCCL_P2P_DISABLE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3

EX_NAME="human/PredGS_4gpu"

torchrun --standalone --nproc_per_node=4 \
    tools/train.py --dist \
    --config_file configs/human/PredGS_SimVP.py \
    --dataname human \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 4 \
    --val_batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 5e-4 \
    --alpha 0.5 \
    --sched cosine \
    --warmup_epoch 0 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  \
    --tb_dir logs_tb \
    --find_unused_parameters \
    --seed 42 --launcher="pytorch" 