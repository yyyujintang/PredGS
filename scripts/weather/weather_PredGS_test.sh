export CUDA_VISIBLE_DEVICES=0
EX_NAME="weather/PredGS_SimVP"

python tools/test.py \
    --config_file configs/weather/t2m_5_625/PredGS_SimVP.py \
    --dataname weather \
    --data_root data \
    --res_dir work_dirs/ \
    --batch_size 16 \
    --ex_name "$EX_NAME"  \


