export CUDA_VISIBLE_DEVICES=0
EX_NAME="kth/PredRNNpp"

python tools/train.py \
    --config_file configs/kth/PredRNNpp.py \
    --dataname kth \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 100 \
    --num_workers 16 \
    --alpha 0.5 \
    --lr 1e-3 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME" 