export CUDA_VISIBLE_DEVICES=0

python tools/test.py \
    -d kth \
    --val_batch_size 64 \
    --data_root data \
    --config_file configs/kth/PredGS_SimVP.py \
    --test \
    --ex_name work_dirs/kth/PredGS_SimVP