export CUDA_VISIBLE_DEVICES=0
EX_NAME="taxibj/RSP"

python tools/train.py \
    --config_file configs/taxibj/RSP.py \
    --dataname taxibj \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 200 \
    --overwrite \
    --lr 5e-4 \
    --opt adamw \
    --fps \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  