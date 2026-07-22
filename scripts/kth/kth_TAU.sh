export CUDA_VISIBLE_DEVICES=0
EX_NAME="kth/TAU"

python tools/train.py \
    --config_file configs/kth/TAU.py \
    --dataname kth \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 4 \
    --epoch 100 \
    --overwrite \
    --alpha 0.1 \
    --lr 1e-3 \
    --opt adamw \
    --fps \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  \
    --tb_dir logs_tb