export CUDA_VISIBLE_DEVICES=0
EX_NAME="human/PredGS_SimVP"

python tools/test.py \
    --config_file configs/human/PredGS_SimVP.py \
    --dataname human \
    --data_root data \
    --res_dir work_dirs/ \
    --val_batch_size 16 \
    --fps \
    --ex_name "$EX_NAME"  \

