work_dirs=work_dirs/weather/TAU
for i in {10,20,30,40,50,100}
do
    python tools/visualizations/vis_video_weather.py \
        -d weather \
        --work_dirs $work_dirs \
        --vis_channel 0 \
        --index $i \
        --save_dirs vis_dirs/weather/TAU
done
work_dirs=work_dirs/weather/PredGS_SimVP
for i in {10,20,30,40,50,100}
do
    python tools/visualizations/vis_video_weather.py \
        -d weather \
        --work_dirs $work_dirs \
        --vis_channel 0 \
        --index $i \
        --save_dirs vis_dirs/weather/PredGS
done