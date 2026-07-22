export CUDA_VISIBLE_DEVICES=0
EX_NAME="weather/PredFormer_TSST_train"

python tools/train.py \
    --config_file configs/weather/t2m_5_625/PredFormer.py \
    --dataname weather \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 5e-4 \
    --sched cosine \
    --warmup_epoch 0 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  