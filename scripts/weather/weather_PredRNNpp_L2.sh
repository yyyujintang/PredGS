#!/usr/bin/env bash
# Q3 / weather baseline (1): PredRNN++ with default L2+reg loss on
# WeatherBench t2m 5.625. Reuses the existing weather PredRNNpp config.
export CUDA_VISIBLE_DEVICES=0
EX_NAME="weather/PredRNNpp_L2"

python tools/train.py \
    --config_file configs/weather/t2m_5_625/PredRNNpp.py \
    --dataname weather \
    --data_root data \
    --res_dir exps \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 5e-4 \
    --opt adamw \
    --weight_decay 1e-2 \
    --deterministic \
    --auto_resume \
    --no_display_method_info \
    --ex_name "$EX_NAME"
