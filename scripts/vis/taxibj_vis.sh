work_dirs=work_dirs/taxibj/TAU
for i in {10,20,30,40,50,100}
do
    python tools/visualizations/vis_video_taxibj.py \
        -d taxibj \
        --work_dirs $work_dirs \
        --vis_channel 0 \
        --index $i \
        --save_dirs vis_dirs/taxibj/TAU
done

work_dirs=work_dirs/taxibj/PredGS_SimVP
for i in {10,20,30,40,50,100}
do
    python tools/visualizations/vis_video_taxibj.py \
        -d taxibj \
        --work_dirs $work_dirs \
        --vis_channel 0 \
        --index $i \
        --save_dirs vis_dirs/taxibj/PredGS
done
