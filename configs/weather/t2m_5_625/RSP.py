method = 'RSP'

model_config = {
    'height': 32,
    'width': 64,
    'patch_size': 4,
    'in_chans': 1,  # 假设输入是RGB图像
    'embed_dim': 256,
    'depth': 2,
    'pre_seq': 12,
    'num_heads': 8,
    'stoch': 32,
    'discrete': 32,
    'decoder_embed_dim': 256,
    'mlp_ratio': 2,
    'norm_pix_loss': True,
    'kl_scale': 0.01,
    'kl_balance': 0.2,
    'kl_freebit': 0.1,
    'noise_scale': 0.5,
    'dropout': 0.1,
    'attn_dropout': 0.1,
    'drop_path': 0.25,
    'pretrained_path': None
    # 'pretrained_path': 'work_dirs/taxibj/2025-05-07-16-35_PredFormer_S_depth4_0->4_sd0.1_dp0.1_ps8_bs16_256_8_32_1e-3_Adamw_onecycle_200ep/checkpoint.pth'
}
