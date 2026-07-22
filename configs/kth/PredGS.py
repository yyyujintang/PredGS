method = 'PredGS'

model_config = {
    # image h w c
    'height': 128,
    'width': 128,
    'num_channels': 1,
    # video length in and out
    'pre_seq': 10,
    'after_seq': 20,
    # patch size
    'patch_size': 8,
    'dim': 256, 
    'heads': 8,
    'dim_head': 32,
    # dropout
    'dropout': 0.1,
    'attn_dropout': 0.1,
    'drop_path': 0.1,
    'scale_dim': 4,
    # depth
    'depth': 1,
    'Ndepth': 2,
    # Gaussian Refinement 配置
    'refine_hidden_dim': 64,
    'refine_num_points': 100,
    'chunk_size': 8,
    'kernel_size': 31,
    'pretrained_path': 'work_dirs/kth/2025-05-26-15-27_PredFormer_MSE_depth2_TSST_sd0.1_dp0.1_lr5e-4_50ep_bs16_ps8_Adamw/checkpoint.pth'

}