# PredGS+TAU on KTH at 64x64, 10->30 (10 input, 20 future, total 30) -- the
# canonical setup used by MCVD/STDiff/LFDM/ExtDM/CVP/ARFree etc., so we can
# directly compare PredGS numbers with the diffusion-VP literature
#
# Differences from configs/kth/PredGS_SimVP.py:
#   height/width: 128 -> 64
#   kernel_size:   51 -> 25 (proportional; 51 was ~half of 128, 25 is ~half of 64)
#   downsample_rate: 8 -> 4 (so features = 64/4 = 16, matching the existing
#                            16x16 down8 KTH setup)
#
# Same train/test person split as OpenSTL (persons 01-16 train / 17-25 test);
# same per-action sampling stride as OpenSTL's KTH dataloader. We do NOT
# attempt to bit-replicate MCVD's preprocessing -- our claim is that PredGS
# is competitive with diffusion VP at the SAME frame setup and resolution
# under standard OpenSTL preprocessing (a fair concession worth noting).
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
    'kernel_size': 25,
    'downsample_rate': 4,
}
