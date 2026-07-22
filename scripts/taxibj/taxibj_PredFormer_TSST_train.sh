export CUDA_VISIBLE_DEVICES=0
EX_NAME="taxibj/PredFormer_TSST_train"

python tools/train.py \
    --config_file configs/taxibj/PredFormer.py \
    --dataname taxibj \
    --data_root data \
    --res_dir work_dirs \
    --batch_size 16 \
    --epoch 50 \
    --overwrite \
    --lr 5e-4 \
    --opt adamw \
    --weight_decay 1e-2 \
    --ex_name "$EX_NAME"  
