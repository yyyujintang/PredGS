export CUDA_VISIBLE_DEVICES=0
EX_NAME="kth/PredFormer"
python tools/train.py \
    --config_file configs/kth/PredFormer.py \
    --dataname kth \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 50 \
    --num_workers 16 \
    --overwrite \
    --lr 1e-4 \
    --from_resume \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  