#!/usr/bin/env bash
# TAU + L2 + diff_div_reg (alpha=0.5) on TaxiBJ -- the original TAU paper
# loss formulation, used as the TAU baseline for the mode-
# selection analysis. Replaces the PredGS pixel-branch (Y) shortcut.
export CUDA_VISIBLE_DEVICES=0
EX_NAME="taxibj/TAU_L2reg"

python tools/train.py \
    --config_file configs/taxibj/TAU_L2reg.py \
    --dataname taxibj \
    --data_root data \
    --res_dir exps \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 5e-4 \
    --alpha 0.5 \
    --opt adamw \
    --weight_decay 1e-2 \
    --deterministic \
    --auto_resume \
    --no_display_method_info \
    --ex_name "$EX_NAME"
