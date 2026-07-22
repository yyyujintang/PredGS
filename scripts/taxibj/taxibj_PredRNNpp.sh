#!/usr/bin/env bash
# (1) Vanilla PredRNN++ + L2 (MSE) on TaxiBJ.
# Hyperparameters match configs/taxibj/PredRNNpp.py exactly:
#   lr=1e-4, sched=cosine, warmup_epoch=5, batch_size=16
# Loss is MSE (PredRNN++'s built-in MSE_criterion); --alpha is unused by
# this method. Used as the L2 baseline for the recurrent-
# backbone head-to-head comparison.
export CUDA_VISIBLE_DEVICES=0
EX_NAME="taxibj/PredRNNpp"

python tools/train.py \
    --config_file configs/taxibj/PredRNNpp.py \
    --dataname taxibj \
    --data_root data \
    --res_dir exps \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 1e-4 \
    --sched cosine \
    --warmup_epoch 5 \
    --opt adamw \
    --weight_decay 1e-2 \
    --deterministic \
    --auto_resume \
    --no_display_method_info \
    --ex_name "$EX_NAME"
