#!/usr/bin/env bash
# Q3 / weather baseline (2): PredRNN++ with L1+SSIM loss (alpha=0.5)
# on WeatherBench t2m 5.625. Apples-to-apples comparison vs the L2 baseline
# above and the PredGS+PredRNN++ run below -- isolates loss contribution.
export CUDA_VISIBLE_DEVICES=0
EX_NAME="weather/PredRNNpp_L1SSIM"

python tools/train.py \
    --config_file configs/weather/t2m_5_625/PredRNNpp_L1SSIM.py \
    --dataname weather \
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
