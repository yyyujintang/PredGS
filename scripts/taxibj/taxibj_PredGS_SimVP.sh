export CUDA_VISIBLE_DEVICES=0


EX_NAME="taxibj/PredGS_SimVP"
python tools/train.py \
    --config_file configs/taxibj/PredGS_SimVP.py \
    --dataname taxibj \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --val_batch_size 64 \
    --epoch 50 \
    --overwrite \
    --lr 5e-4 \
    --alpha 0.5 \
    --deterministic \
    --auto_resume \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  \
    --tb_dir logs_tb