#!/usr/bin/env bash
# Q3 / TaxiBJ recurrent-backbone (PredRNN_L1SSIM). All 3 share identical lr/sched
# so the comparison vs PredRNN++ baseline + PredGS+PredRNN is apples-to-apples.
export CUDA_VISIBLE_DEVICES=0
EX_NAME="taxibj/PredRNN_L1SSIM"

python tools/train.py \
    --config_file configs/taxibj/PredRNN_L1SSIM.py \
    --dataname taxibj \
    --data_root data \
    --res_dir exps \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 1e-4 \
    --sched cosine \
    --warmup_epoch 5 \
    --alpha 0.5 \
    --opt adamw \
    --weight_decay 1e-2 \
    --deterministic \
    --auto_resume \
    --no_display_method_info \
    --ex_name "$EX_NAME"
