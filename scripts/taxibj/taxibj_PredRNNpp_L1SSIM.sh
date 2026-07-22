#!/usr/bin/env bash
# (2) PredRNN++ + L1+SSIM (matched-loss PredRNN++ baseline).
# Same hyperparameters as configs/taxibj/PredRNNpp.py (lr=1e-4, cosine,
# warmup_epoch=5, batch_size=16). Loss is replaced inside the model:
# (1 - alpha) * L1 + alpha * SSIM, alpha=0.5 (see methods/PredRNNpp_L1SSIM.py).
export CUDA_VISIBLE_DEVICES=0
EX_NAME="taxibj/PredRNNpp_L1SSIM"

python tools/train.py \
    --config_file configs/taxibj/PredRNNpp_L1SSIM.py \
    --dataname taxibj \
    --data_root data \
    --res_dir exps \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 1e-4 \
    --alpha 0.5 \
    --sched cosine \
    --warmup_epoch 5 \
    --opt adamw \
    --weight_decay 1e-2 \
    --deterministic \
    --auto_resume \
    --no_display_method_info \
    --ex_name "$EX_NAME"
