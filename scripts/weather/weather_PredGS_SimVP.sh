export CUDA_VISIBLE_DEVICES=0

EX_NAME="weather/PredGS_SimVP"


python tools/train.py \
    --config_file configs/weather/t2m_5_625/PredGS_SimVP.py \
    --dataname weather \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --val_batch_size 64 \
    --epoch 50 \
    --overwrite \
    --lr 5e-3 \
    --lr_refine 1e-4 \
    --sched cosine \
    --alpha 0.5 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME" \
    --tb_dir logs_tb