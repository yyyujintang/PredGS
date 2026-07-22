"""
SEVIR VIL dataloader for PredGS.
Follows DiffCast's data loading approach:
  - Reads directly from raw SEVIR HDF5 files
  - Date-based train/val/test split (same as DiffCast)
  - VIL rescaled to [0,1] via /255
  - Resized from 384x384 to 128x128
  - seq_len=25, stride=5, input=5 frames, output=20 frames
"""

import os
import datetime
import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from openstl.datasets.utils import create_loader


class SEVIRDataset(Dataset):
    """SEVIR VIL dataset that reads from raw HDF5 files with date-based splitting."""

    def __init__(self, dataset_dir, pre_seq_length=5, aft_seq_length=20,
                 img_size=128, raw_seq_len=49, stride=5,
                 start_date=None, end_date=None, shuffle=False, shuffle_seed=1):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.pre_seq_length = pre_seq_length
        self.aft_seq_length = aft_seq_length
        self.seq_len = pre_seq_length + aft_seq_length
        self.raw_seq_len = raw_seq_len
        self.stride = stride
        self.img_size = img_size
        self.mean = 0
        self.std = 1

        assert self.seq_len <= self.raw_seq_len

        catalog_path = os.path.join(dataset_dir, "CATALOG.csv")
        sevir_data_dir = os.path.join(dataset_dir, "data")

        catalog = pd.read_csv(catalog_path, parse_dates=['time_utc'], low_memory=False)

        if start_date is not None:
            catalog = catalog[catalog.time_utc > start_date]
        if end_date is not None:
            catalog = catalog[catalog.time_utc <= end_date]

        # Only keep events with no missing data
        catalog = catalog[catalog.pct_missing == 0]

        # Filter for VIL only
        vil_catalog = catalog[catalog.img_type == 'vil']

        # Remove duplicate IDs (known SEVIR bug)
        vil_catalog = vil_catalog.groupby('id').filter(lambda x: x.shape[0] == 1)

        if shuffle:
            vil_catalog = vil_catalog.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
        else:
            vil_catalog = vil_catalog.reset_index(drop=True)

        self.samples = vil_catalog[['file_name', 'file_index']].values
        self.sevir_data_dir = sevir_data_dir

        self.num_seq_per_event = 1 + (self.raw_seq_len - self.seq_len) // self.stride
        self.total_sequences = len(self.samples) * self.num_seq_per_event

        self._hdf_files = {}
        unique_files = np.unique(self.samples[:, 0])
        for f in unique_files:
            fpath = os.path.join(self.sevir_data_dir, f)
            self._hdf_files[f] = h5py.File(fpath, 'r')

        self.transform = transforms.Resize((img_size, img_size))

    def __len__(self):
        return self.total_sequences

    def __getitem__(self, index):
        event_idx = index // self.num_seq_per_event
        seq_idx = index % self.num_seq_per_event
        seq_start = seq_idx * self.stride

        fname = self.samples[event_idx, 0]
        file_index = int(self.samples[event_idx, 1])

        # Read from HDF5: shape (1, H, W, raw_seq_len), dtype int16
        data = self._hdf_files[fname]['vil'][file_index:file_index + 1, :, :,
                                              seq_start:seq_start + self.seq_len]

        # (1, H, W, T) -> (T, H, W), rescale to [0, 1]
        data = data[0].transpose(2, 0, 1).astype(np.float32) / 255.0

        # (T, H, W) -> (T, 1, H, W) for resize
        data = torch.from_numpy(data).unsqueeze(1)

        # Resize from 384x384 to img_size x img_size
        # transforms.Resize expects (*, H, W), so reshape
        T, C, H, W = data.shape
        data = data.view(T * C, H, W)
        data = self.transform(data)
        data = data.view(T, C, self.img_size, self.img_size)

        X = data[:self.pre_seq_length]   # [pre_seq, 1, H, W]
        Y = data[self.pre_seq_length:]   # [aft_seq, 1, H, W]

        return X, Y

    def close(self):
        for f in self._hdf_files:
            self._hdf_files[f].close()
        self._hdf_files = {}

    def __del__(self):
        self.close()


def load_data(batch_size, val_batch_size, data_root, num_workers=4,
              pre_seq_length=None, aft_seq_length=None, in_shape=None,
              distributed=False, use_augment=False, use_prefetcher=False, drop_last=False):

    dataset_dir = os.path.join(data_root, 'sevir')

    # DiffCast's date-based split
    train_end = datetime.datetime(2019, 1, 1)
    val_end = datetime.datetime(2019, 10, 1)

    train_dataset = SEVIRDataset(
        dataset_dir, pre_seq_length=pre_seq_length, aft_seq_length=aft_seq_length,
        img_size=128, stride=5, start_date=None, end_date=train_end, shuffle=True)

    val_dataset = SEVIRDataset(
        dataset_dir, pre_seq_length=pre_seq_length, aft_seq_length=aft_seq_length,
        img_size=128, stride=5, start_date=train_end, end_date=val_end, shuffle=False)

    test_dataset = SEVIRDataset(
        dataset_dir, pre_seq_length=pre_seq_length, aft_seq_length=aft_seq_length,
        img_size=128, stride=5, start_date=val_end, end_date=None, shuffle=False)

    dataloader_train = create_loader(
        train_dataset, batch_size=batch_size,
        shuffle=True, is_training=True,
        pin_memory=True, drop_last=True,
        num_workers=num_workers,
        distributed=distributed, use_prefetcher=use_prefetcher)

    dataloader_vali = create_loader(
        val_dataset, batch_size=val_batch_size,
        shuffle=False, is_training=False,
        pin_memory=True, drop_last=drop_last,
        num_workers=num_workers,
        distributed=distributed, use_prefetcher=use_prefetcher)

    dataloader_test = create_loader(
        test_dataset, batch_size=val_batch_size,
        shuffle=False, is_training=False,
        pin_memory=True, drop_last=drop_last,
        num_workers=num_workers,
        distributed=distributed, use_prefetcher=use_prefetcher)

    return dataloader_train, dataloader_vali, dataloader_test


if __name__ == '__main__':
    dataloader_train, dataloader_vali, dataloader_test = load_data(
        batch_size=4, val_batch_size=4,
        data_root='data',
        num_workers=0,
        pre_seq_length=5, aft_seq_length=20)

    print(f"Train: {len(dataloader_train)} batches, "
          f"Val: {len(dataloader_vali)} batches, "
          f"Test: {len(dataloader_test)} batches")
    for X, Y in dataloader_train:
        print(f"X: {X.shape}, Y: {Y.shape}")
        print(f"X range: [{X.min():.4f}, {X.max():.4f}]")
        break
