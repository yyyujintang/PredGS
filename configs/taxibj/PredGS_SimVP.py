method = 'PredGS'

model_config = {
    'pre_seq': 4, 
    'num_channels': 2, 
    #
    'height': 32, 
    'width': 32,
    #
    'hid_S': 32, 
    'hid_T': 256, 
    'N_S': 2, 
    'N_T': 8, 
    'model_type': 'tau',
    # 'model_type': 'gSTA',
    # 'model_type': 'incepu',
    'mlp_ratio': 8.0, 
    'drop': 0.0, 
    'drop_path': 0.1,
    'spatio_kernel_enc': 3, 
    'spatio_kernel_dec': 3,
    'refine_num_points': 300, 
    'kernel_size': 21,
    'downsample_rate': 2
}