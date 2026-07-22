method = 'PredGS'

model_config = {
    # image h w c
    'height': 32,
    'width': 32,
    'num_channels': 2,
    # video length in and out
    'pre_seq': 4,
    'after_seq': 4,
    # patch size
    'patch_size': 4,
    'dim': 256, 
    'heads': 8,
    'dim_head': 32,
    # dropout
    'dropout': 0.0,
    'attn_dropout': 0.0,
    'drop_path': 0.0,
    'scale_dim': 4,
    # depth
    'depth': 1,
    'Ndepth': 2, # For FullAttention-8, for BinaryST, BinaryST, FacST, FacTS-4, for TST,STS-3, for TSST, STTS-2
    'temporal_layers': 4,
    # Gaussian Refinement 配置
    'refine_hidden_dim': 128,
    'refine_num_points': 500,
    'kernel_size': 15,
    'alpha_thresh': 0.01,
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-09-18-26_PredGS_recon_2d+1d_ks3_1e-3_dim128_num500_ks15_Adamw_onecycle_50ep/checkpoint.pth',
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-09-18-00_PredGS_recon_2d+1d_ks3_1e-3_dim128_num200_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-10-16-52_PredGS_recon_mseloss_2d+1d_ks3_1e-3_dim128_num200_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-10-17-40_PredGS_recon_mseloss_2d+1d_ks3_1e-3_dim128_num1000_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-11-21-19_PredGS_recon_conv5_init_log0.8_0.1_2d+1d_1e-3_dim128_num300_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-11-20-12_PredGS_recon_conv5_init_alphalog0.8_color0.1_2d+1d_1e-3_dim128_num200_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-12-19-27_PredGS_recon_cuda_conv5_init_log0.8_0.1_2d+1d_1e-3_dim128_num300_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-11-21-23_PredGS_recon_conv5_init_log0.8_0.1_2d+1d_1e-3_dim128_num1000_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 0.062 GeLU用ReLU？
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-15-22-06_PredGS_recon_dim128_8x8_conv5_TAU_1e-3_dim128_num300_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 0.0606
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-15-22-23_PredGS_recon_allRelu_8x8_conv5_TAU_1e-3_dim128_num300_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 0.0835
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-17-12-08_PredGS_recon_5e-4_alpha0.8_fetchfeature_alphachannel_num300_initgrid_5x5_TAU_init_llRelu_8x8_dim128_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 0.0500
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-17-13-57_PredGS_recon_1e-4_alpha0.8_fetchfeature_alphachannel_num300_initgrid_5x5_TAU_init_llRelu_8x8_dim128_ks15_Adamw_onecycle_50ep/checkpoint.pth'
    # 0.0442
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-18-18-30_PredGS_recon_intensity_init_num300_50ep_dim128_1e-4_alpha0.8_fetchfeature_alphachannel_initgrid_5x5_8x8_ks15_Adamw_onecycle/checkpoint.pth'
    # 0.0319
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-20-14-36_PredGS_recon_alpha0.5_L1+SSIM_alpha0.0_intensity_init_num300_dim128_1e-4_fetchfeature_alphachannel_initgrid_5x5_8x8_ks15_Adamw_onecycle/checkpoint.pth'
    # 0.0206
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-20-13-33_PredGS_recon_1000ep_alpha0.0_intensity_init_num300_dim128_1e-4_fetchfeature_alphachannel_initgrid_5x5_8x8_ks15_Adamw_onecycle/checkpoint.pth'
    # 0.0254
    # 'pretrained_path': 'work_dirs/taxibj/2025-06-17-20-50_PredGS_recon_num500_50ep_dim128_1e-4_alpha0.8_fetchfeature_alphachannel_initgrid_5x5_8x8_ks15_Adamw_onecycle/checkpoint.pth'
}
