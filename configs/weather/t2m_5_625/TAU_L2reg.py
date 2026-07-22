method = 'TAU_L2reg'
# model
spatio_kernel_enc = 3
spatio_kernel_dec = 3
model_type = 'tau'
hid_S = 32
hid_T = 256
N_T = 8
N_S = 2
# alpha is overridden by --alpha on the command line; default 0.5 here so
# config-only loads still produce a sane regularizer weight.
alpha = 0.5
# training
lr = 5e-3
batch_size = 16
drop_path = 0.1
warmup_epoch = 0
