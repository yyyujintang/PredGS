export CUDA_VISIBLE_DEVICES=0
EX_NAME="human/PredGS_SimVP"

python tools/train.py \
    --config_file configs/human/PredGS_SimVP.py \
    --dataname human \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 8 \
    --val_batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 1e-3 \
    --alpha 0.5 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  \
    --tb_dir logs_tb
