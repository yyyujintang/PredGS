work_dirs=work_dirs/kth/TAU
for i in {10,20,30,40,50,100}
do
    python tools/visualizations/vis_video_kth.py \
        -d kth \
        --work_dirs $work_dirs \
        --vis_channel 0 \
        --index $i \
        --save_dirs vis_dirs/kth/TAU
done

work_dirs=work_dirs/kth/PredGS_SimVP
for i in {10,20,30,40,50,100}
do
    python tools/visualizations/vis_video_kth.py \
        -d kth \
        --work_dirs $work_dirs \
        --vis_channel 0 \
        --index $i \
        --save_dirs vis_dirs/kth/PredGS
done