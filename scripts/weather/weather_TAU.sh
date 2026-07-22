export CUDA_VISIBLE_DEVICES=0
EX_NAME="weather/TAU"

python tools/train.py \
    --config_file configs/weather/t2m_5_625/TAU.py \
    --dataname weather \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 5e-3 \
    --alpha 0.1 \
    --sched cosine \
    --opt adamw \
    --fps \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  \
    --tb_dir logs_tb
