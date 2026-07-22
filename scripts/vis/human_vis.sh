work_dirs=work_dirs/human/TAU
for i in {10,20,30,40,50,100}
do
    python tools/visualizations/vis_video_human.py \
        -d human \
        --work_dirs $work_dirs \
        --vis_channel 0 \
        --index $i \
        --save_dirs vis_dirs/human/TAU
done
work_dirs=work_dirs/human/PredGS_SimVP
for i in {10,20,30,40,50,100}
do
    python tools/visualizations/vis_video_human.py \
        -d human \
        --work_dirs $work_dirs \
        --vis_channel 0 \
        --index $i \
        --save_dirs vis_dirs/human/PredGS
done
