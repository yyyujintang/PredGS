method = 'PredGS'

model_config = {
    'pre_seq': 4, 
    'num_channels': 3, 
    'height': 256, 
    'width': 256,
    'hid_S': 64, 
    'hid_T': 512, 
    'N_S': 4, 
    'N_T': 8, 
    'model_type': 'tau',
    'mlp_ratio': 8.0, 
    'drop': 0.0, 
    'drop_path': 0.1,
    'spatio_kernel_enc': 3, 
    'spatio_kernel_dec': 3,
    'refine_num_points': 400, 
    'kernel_size': 51,
    'downsample_rate': 16
}
