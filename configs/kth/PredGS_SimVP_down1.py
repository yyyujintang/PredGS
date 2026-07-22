"""PredGS+TAU on KTH with downsample_rate=1 (no downsampling, 128x128 features).

Downsample-rate sensitivity
sweep. All hyperparameters identical to ``configs/kth/PredGS_SimVP.py`` except
``downsample_rate`` which is set to 1 (so the linear MLP heads see the full
128x128 feature map flattened).
"""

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
    'mlp_ratio': 8.0,
    'drop': 0.0,
    'drop_path': 0.1,
    'spatio_kernel_enc': 3,
    'spatio_kernel_dec': 3,
    'refine_num_points': 400,
    'kernel_size': 51,
    'downsample_rate': 1
}
