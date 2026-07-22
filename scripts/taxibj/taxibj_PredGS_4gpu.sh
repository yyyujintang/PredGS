#!/usr/bin/env bash
PYTHON=${PYTHON:-"python"}
# export PORT=11778
export NCCL_P2P_DISABLE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
# NNODES=${NNODES:-1}
# NODE_RANK=${NODE_RANK:-0}
# # PORT=${PORT:-29500}
# MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

EX_NAME="taxibj/PredGS_4gpu"

torchrun --standalone --nproc_per_node=4 \
    tools/train.py --dist \
    --config_file configs/taxibj/PredGS_SimVP.py \
    --dataname taxibj \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 4 \
    --val_batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 5e-4 \
    --alpha 0.5 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  \
    --tb_dir logs_tb \
    --seed 42 --launcher="pytorch" 