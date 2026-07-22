import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from openstl.datasets.utils import create_loader

class TaxibjGaussDataset(Dataset):
    """Taxibj Dataset returning raw frames and Gaussian features, with normalization."""
    def __init__(self, X, Y, gauss_X, gauss_Y, mean, std, use_augment=False):
        """
        Args:
            X: np.ndarray, shape [N, T, C, H, W], values normalized to [0,1]
            Y: np.ndarray, shape [N, T, C, H, W]
            gauss_X: np.ndarray, shape [N, T, Np, D]
            gauss_Y: np.ndarray, shape [N, T, Np, D]
            mean: np.ndarray, shape [D,]  (computed from train gauss_X)
            std: np.ndarray, shape [D,]
            use_augment: bool, whether to apply random flip
        """
        super().__init__()
        # raw data
        self.X = torch.from_numpy(X).float()    # [N, T, C, H, W]
        self.Y = torch.from_numpy(Y).float()
        self.X = (self.X+1) / 2  # channel is 2
        self.Y = (self.Y+1) / 2
        # gaussian features
        self.gX = torch.from_numpy(gauss_X).float()  # [N, T, Np, D]
        self.gY = torch.from_numpy(gauss_Y).float()
        # stats for normalization
        self.mean = 0
        self.std = 1
        self.mean_gauss = torch.from_numpy(mean).float()   # [D]
        self.std_gauss  = torch.from_numpy(std).float()
        self.use_augment = use_augment

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x  = self.X[idx]   # [T, C, H, W]
        y  = self.Y[idx]
        gx = self.gX[idx]  # [T, Np, D]
        gy = self.gY[idx]
        # normalize gaussian features
        gx = (gx - self.mean_gauss) / self.std_gauss
        gy = (gy - self.mean_gauss) / self.std_gauss

        if self.use_augment and random.random() < 0.5:
            # horizontal flip on images
            x = torch.flip(x, dims=[3])
            y = torch.flip(y, dims=[3])
            # flip gaussian x-coordinate (assume channel 0 is x)
            gx[...,0] = -gx[...,0]
            gy[...,0] = -gy[...,0]

        # return x, y, gx, gy
        return gx, gy

def load_data_gauss(batch_size, val_batch_size, data_root, num_workers=4, 
                    in_shape=None, pre_seq_length=None, aft_seq_length=None,
                    distributed=False, use_augment=False, use_prefetcher=False,
                    drop_last=False):
    """
    Returns:
        loader_train, loader_val, loader_test
    """

    # load raw dataset
    ds = np.load(os.path.join(data_root, 'taxibj/dataset.npz'))
    X_train, Y_train = ds['X_train'], ds['Y_train']
    X_test,  Y_test  = ds['X_test'],  ds['Y_test']

    # load gaussian features (combined .npz)
    gds = np.load(os.path.join(data_root, 'taxibj/gauss_all_xy.npz'))
    gauss_X_train = gds['gauss_X_train']
    gauss_Y_train = gds['gauss_Y_train']
    gauss_X_test  = gds['gauss_X_test']
    gauss_Y_test  = gds['gauss_Y_test']

    # load stats (train mean/std only)
    stats = np.load(os.path.join(data_root, 'taxibj/gauss_xy_stats.npz'))
    mean = stats['mean_X']  # shape [D]
    std  = stats['std_X']

    assert X_train.shape[1] == pre_seq_length and Y_train.shape[1] == aft_seq_length

    # datasets
    train_set = TaxibjGaussDataset(
        X=X_train, Y=Y_train,
        gauss_X=gauss_X_train, gauss_Y=gauss_Y_train,
        mean=mean, std=std,
        use_augment=use_augment
    )
    test_set = TaxibjGaussDataset(
        X=X_test, Y=Y_test,
        gauss_X=gauss_X_test, gauss_Y=gauss_Y_test,
        mean=mean, std=std,
        use_augment=False
    )

    # loaders
    loader_train = create_loader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        is_training=True,
        pin_memory=True,
        drop_last=True,
        num_workers=num_workers,
        distributed=distributed,
        use_prefetcher=use_prefetcher
    )
    loader_val = create_loader(
        test_set,
        batch_size=val_batch_size,
        shuffle=False,
        is_training=False,
        pin_memory=True,
        drop_last=drop_last,
        num_workers=num_workers,
        distributed=distributed,
        use_prefetcher=use_prefetcher
    )
    loader_test = create_loader(
        test_set,
        batch_size=val_batch_size,
        shuffle=False,
        is_training=False,
        pin_memory=True,
        drop_last=drop_last,
        num_workers=num_workers,
        distributed=distributed,
        use_prefetcher=use_prefetcher
    )

    return loader_train, loader_val, loader_test

# Example usage
if __name__ == '__main__':
    train_loader, val_loader, test_loader = load_data_gauss(
        batch_size=16,
        val_batch_size=16,
        data_root='/jupyter/ea120_zt/Baguan-S2S-master/00yujin/OpenSTL/data',
        num_workers=4,
        pre_seq_length=4,
        aft_seq_length=4,
        distributed=False,
        use_augment=True,
        use_prefetcher=False,
        drop_last=False
    )
    for x, y, gx, gy in train_loader:
        print(x.shape, y.shape, gx.shape, gy.shape)
        break
    for x, y, gx, gy in test_loader:
        print(x.shape, y.shape, gx.shape, gy.shape)
        break


