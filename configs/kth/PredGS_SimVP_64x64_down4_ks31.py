# PredGS+TAU on KTH at 64x64, 10->30, down=4 (feature 16x16), ks=31.
# For comparison with diffusion-based video prediction methods.
method = 'PredGS'

model_config = {
    'pre_seq': 10,
    'num_channels': 1,
    'height': 64,
    'width': 64,
    'hid_S': 64,
    'hid_T': 256,
    'N_S': 2,
    'N_T': 6,
    'model_type': 'tau',
    'mlp_ratio': 8.0,
    'drop': 0.0,
    'drop_path': 0.1,
    'spatio_kernel_enc': 3,
    'spatio_kernel_dec': 3,
    'refine_num_points': 400,
    'kernel_size': 31,
    'downsample_rate': 4,   # feature 16x16
}
