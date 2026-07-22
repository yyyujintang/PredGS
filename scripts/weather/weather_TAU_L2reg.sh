#!/usr/bin/env bash
# TAU + L2 + diff_div_reg on WeatherBench (T2m, 5.625deg, 12->12).
# alpha = 0.5 (regularizer weight); matches the setup we used
# on TaxiBJ. Used as the real TAU baseline for mode-selection on WB.
export CUDA_VISIBLE_DEVICES=0
EX_NAME="weather/TAU_L2reg"

python tools/train.py \
    --config_file configs/weather/t2m_5_625/TAU_L2reg.py \
    --dataname weather \
    --data_root data \
    --res_dir exps \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 5e-3 \
    --alpha 0.5 \
    --sched cosine \
    --opt adamw \
    --weight_decay 1e-2 \
    --deterministic \
    --auto_resume \
    --no_display_method_info \
    --ex_name "$EX_NAME"
