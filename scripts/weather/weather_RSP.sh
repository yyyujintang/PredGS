export CUDA_VISIBLE_DEVICES=0
EX_NAME="weather/RSP"

python tools/train.py \
    --config_file configs/weather/t2m_5_625/RSP.py \
    --dataname weather \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 5e-4 \
    --fps \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME" 