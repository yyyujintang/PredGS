export CUDA_VISIBLE_DEVICES=0
EX_NAME="human/TAU"

python tools/train.py \
    --config_file configs/human/TAU.py \
    --dataname human \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 50 \
    --sched cosine \
    --warmup_epoch 0 \
    --overwrite \
    --alpha 0.5 \
    --lr 1e-3 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME" \
    --tb_dir logs_tb