export CUDA_VISIBLE_DEVICES=0
EX_NAME="kth/PredGS_SimVP"

python tools/train.py \
    --config_file configs/kth/PredGS_SimVP.py \
    --dataname kth \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 4 \
    --epoch 100 \
    --alpha 0.5 \
    --overwrite \
    --lr 1e-3 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME" \
    --tb_dir logs_tb
