method = 'PredGS'

model_config = {
    'pre_seq': 10, 
    'num_channels': 1, 
    # 
    'height': 128, 
    'width': 128,
    # 
    'hid_S': 64, 
    'hid_T': 256, 
    'N_S': 2, 
    'N_T': 6, 
    'model_type': 'tau',
    # 'model_type': 'gSTA',
    # 'model_type': 'incepu',
    'mlp_ratio': 8.0, 
    'drop': 0.0, 
    'drop_path': 0.1,
    'spatio_kernel_enc': 3, 
    'spatio_kernel_dec': 3,
    'refine_num_points': 400, 
    'kernel_size': 51,
    'downsample_rate': 8
}
