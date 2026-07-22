method = 'TAU_L2reg'
# model
spatio_kernel_enc = 3
spatio_kernel_dec = 3
model_type = 'tau'
hid_S = 32
hid_T = 256
N_T = 8
N_S = 2
# alpha is the diff_div_reg weight in the L2+reg loss; the launch script
# overrides this to 0.5 for the TAU baseline. Keep 0.1 here so
# bare config-only loads (e.g. unit tests) still work.
alpha = 0.1
# training
lr = 5e-4
batch_size = 16
drop_path = 0.1
sched = 'cosine'
warmup_epoch = 5
