export CUDA_VISIBLE_DEVICES=0
EX_NAME="taxibj/TAU"

python tools/train.py \
    --config_file configs/taxibj/TAU.py \
    --dataname taxibj \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 50 \
    --alpha 0.1 \
    --deterministic \
    --lr 5e-4 \
    --opt adamw \
    --fps \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  \
    --tb_dir logs_tb