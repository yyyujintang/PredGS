import os
import numpy as np
import random
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class RadarDataset(Dataset):
    """Radar Dataset for sequential images"""

    def __init__(self, data_root, use_augment=False, mode='train'):
        super(RadarDataset, self).__init__()
        self.use_augment = use_augment

        self.radar_data_path = os.path.join(data_root, 'RADAR_1D_2024/RADAR_1D_2024')

        if not os.path.exists(self.radar_data_path):
            raise ValueError(f"The specified data directory does not exist: {self.radar_data_path}")

        # Read all the .npy files and sort by file name
        self.file_names = sorted([f for f in os.listdir(self.radar_data_path) if f.endswith('.npy')])

        # Calculate split indices
        total_files = len(self.file_names)
        train_size = int(0.8 * total_files)
        val_size = int(0.1 * total_files)
        
        # Determine the split indices based on mode
        if mode == 'train':
            self.file_names = self.file_names[:train_size]
        elif mode == 'val':
            self.file_names = self.file_names[train_size:train_size + val_size]
        elif mode == 'test':
            self.file_names = self.file_names[train_size + val_size:]
        else:
            raise ValueError("Mode should be 'train', 'val', or 'test'.")

        # Define image resize transformation with antialias
        self.resize_transform = transforms.Resize((256, 256), antialias=True)
        self.mean = None
        self.std = None

    def __len__(self):
        # Return the number of files for the current mode
        return len(self.file_names)

    def __getitem__(self, index):
        # Load data from the respective .npy file
        file_path = os.path.join(self.radar_data_path, self.file_names[index])
        data = np.load(file_path)  # [40, 1, 714, 761]

        # Extract sequences
        x_seq = data[20:30] / 70  # First 30 frames
        y_seq = data[30:40] / 70  # Last 10 frames
        # x_seq = (data[20:30]-4.86) / 11.52  # First 30 frames
        # y_seq = (data[30:40]-4.86) / 11.52  # Last 10 frames
        # x_seq = data[20:30] / 256  # First 30 frames
        # y_seq = data[30:40] / 256  # Last 10 frames

        # Convert to tensor
        data_tensor = torch.from_numpy(x_seq).float()  # [30, 1, 714, 761]
        labels_tensor = torch.from_numpy(y_seq).float()  # [10, 1, 714, 761]

        # data_tensor = torch.clamp(data_tensor, min=0.0)
        # labels_tensor = torch.clamp(labels_tensor, min=0.0)

        # Resize images to 256x256
        data_tensor = self.resize_transform(data_tensor)
        labels_tensor = self.resize_transform(labels_tensor)

        # data_tensor = self.max_pool_resize(data_tensor, (256, 256))
        # labels_tensor = self.max_pool_resize(labels_tensor, (256, 256))

        if self.use_augment:
            # Perform augmentation on the concatenated data
            seqs = self._augment_seq(torch.cat([data_tensor, labels_tensor], dim=0))  # Concatenate to augment
            data_tensor = seqs[20:30, ...] / 70 # Get augmented data
            labels_tensor = seqs[30:40, ...] / 70 # Get augmented labels
            # data_tensor = seqs[20:30, ...] / 256 # Get augmented data
            # labels_tensor = seqs[30:40, ...] / 256 # Get augmented labels

        return data_tensor, labels_tensor
        # 使用最大插值缩放到256x256
        # data_tensor = self.max_pool_resize(data_tensor, (256, 256))
        # labels_tensor = self.max_pool_resize(labels_tensor, (256, 256))

        # return data_tensor, labels_tensor

    def max_pool_resize(self, img_tensor, size):
        """
        使用最大值插值进行尺寸变化.
        
        :param img_tensor: 输入的图像张量
        :param size: 目标尺寸 (height, width)
        :return: 变换后的图像张量
        """
        # 获取当前张量的尺寸
        n, c, h, w = img_tensor.size()  # n: batch size, c: channels, h: height, w: width
        target_height, target_width = size  # target size

        # 计算缩放因子
        scale_h = h / target_height
        scale_w = w / target_width

        # 创建目标张量
        resized_img = torch.empty(n, c, target_height, target_width)

        # 使用最大值插值
        for i in range(target_height):
            for j in range(target_width):
                h_start = int(i * scale_h)
                h_end = int((i + 1) * scale_h)
                w_start = int(j * scale_w)
                w_end = int((j + 1) * scale_w)

                # 确保边界不越界
                h_end = min(h_end, h)
                w_end = min(w_end, w)

                # 获取当前区域的最大值
                resized_img[:, :, i, j] = img_tensor[:, :, h_start:h_end, w_start:w_end].max(dim=2)[0].max(dim=2)[0]

        return resized_img

    def _augment_seq(self, seqs):
        """Augmentations as a video sequence"""
        # Random Flip
        if self.use_augment and random.randint(0, 1):
            seqs = torch.flip(seqs, dims=(3,))  # horizontal flip
        return seqs

def load_data(batch_size, val_batch_size, data_root, num_workers=4, use_augment=False):
    # Create datasets for training, validation, and testing
    train_dataset = RadarDataset(data_root, use_augment=use_augment, mode='train')
    val_dataset = RadarDataset(data_root, use_augment=use_augment, mode='val')
    test_dataset = RadarDataset(data_root, use_augment=use_augment, mode='test')

    # Create DataLoader for training
    dataloader_train = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    # Create DataLoader for validation
    dataloader_val = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    # Create DataLoader for testing
    dataloader_test = DataLoader(
        test_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    return dataloader_train, dataloader_val, dataloader_test

import time

if __name__ == '__main__':
    # 指定数据根目录和其他参数
    data_root = '/jupyter/ea120_zt/Baguan-S2S-master/00yujin/data'
    batch_size = 16
    val_batch_size = 16
    num_workers = 16
    use_augment = False  # 固定为 False，确保可重复性

    # 加载数据
    dataloader_train, _, dataloader_test = load_data(
        batch_size=batch_size,
        val_batch_size=val_batch_size,
        data_root=data_root,
        num_workers=num_workers,
        use_augment=use_augment
    )

    # 打印训练集和测试集的大小
    print("Training samples:", len(dataloader_train.dataset))
    print("Testing samples:", len(dataloader_test.dataset))

    # 测试训练集加载性能
    start_time_train = time.time()
    for item in dataloader_train:
        print("Train batch shapes:", item[0].shape, item[1].shape)
        break  # 只打印第一批次
    end_time_train = time.time()

    # 打印训练集加载所需时间
    print(f"Time taken to load training data: {end_time_train - start_time_train:.2f} seconds")

    # 测试测试集加载性能
    start_time_test = time.time()
    for item in dataloader_test:
        print("Test batch shapes:", item[0].shape, item[1].shape)
        break  # 只打印第一批次
    end_time_test = time.time()

    # 打印测试集加载所需时间
    print(f"Time taken to load testing data: {end_time_test - start_time_test:.2f} seconds")
