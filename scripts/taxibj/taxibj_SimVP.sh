export CUDA_VISIBLE_DEVICES=0
EX_NAME="taxibj/SimVP"

python tools/train.py \
    --config_file configs/taxibj/SimVP.py \
    --dataname taxibj \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 50 \
    --lr 1e-3 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  