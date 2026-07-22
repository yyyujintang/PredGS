import time
import torch
import torch.nn as nn
from tqdm import tqdm
from timm.utils import AverageMeter

from openstl.models import SimVP_Model
from openstl.utils import reduce_tensor
from .base_method import Base_method

import torch.nn.functional as F
import math
import cv2

def SSIM_loss(pred: torch.Tensor,
              true: torch.Tensor,
              window_size: int = 11,
              window_sigma: float = 1.5,
              data_range: float = 255.0) -> torch.Tensor:
    """
    Compute SSIM-based loss between pred and true.

    Args:
        pred:  Tensor of shape [B, C, H, W], values in [0, data_range].
        true:  Tensor of shape [B, C, H, W].
        window_size:  Size of the Gaussian window (default=11).
        window_sigma: Sigma for the Gaussian kernel (default=1.5).
        data_range:   Value range of images (default=255).

    Returns:
        A scalar Tensor in [0,1].
    """
    # Constants
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    B, C, H, W = pred.shape

    # Create 1D Gaussian kernel coordinates
    coords = torch.arange(window_size, device=pred.device, dtype=pred.dtype) \
             - (window_size // 2)
    # 1D Gaussian
    g = torch.exp(-(coords**2) / (2 * window_sigma**2))
    g = g / g.sum()
    # 2D window: outer product
    window = g[:, None] * g[None, :]
    # shape to [C,1,ws,ws] for depthwise conv
    window = window.view(1, 1, window_size, window_size).expand(C, 1, window_size, window_size)

    # same padding on H,W
    pad = window_size // 2

    # Compute local means
    mu1 = F.conv2d(pred, window, padding=pad, groups=C)
    mu2 = F.conv2d(true, window, padding=pad, groups=C)

    mu1_sq  = mu1.pow(2)
    mu2_sq  = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    # Compute variances & covariance
    sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(true * true, window, padding=pad, groups=C) - mu2_sq
    sigma12   = F.conv2d(pred * true, window, padding=pad, groups=C) - mu1_mu2

    # SSIM map and mean
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    ssim = ssim_map.mean()

    # return normalized loss
    return torch.clamp((1 - ssim) / 2, 0.0, 1.0)

def frequency_loss(pred, target, cutoff_ratio=1.0, dim=1):
    # pred, target: [B, T, C, H, W]
    pred_fft = torch.fft.rfft(pred, dim=dim)
    target_fft = torch.fft.rfft(target, dim=dim)
    
    F = pred_fft.shape[dim]
    cutoff = int(F * cutoff_ratio)
    
    pred_fft_low = pred_fft[:, :cutoff]
    target_fft_low = target_fft[:, :cutoff]
    
    loss = (pred_fft_low - target_fft_low).abs().mean()
    return loss

class SimVP(Base_method):
    r"""SimVP

    Implementation of `SimVP: Simpler yet Better Video Prediction
    <https://arxiv.org/abs/2206.05099>`_.

    """

    def __init__(self, args, device, steps_per_epoch):
        Base_method.__init__(self, args, device, steps_per_epoch)
        self.model = self._build_model(self.config)
        self.model_optim, self.scheduler, self.by_epoch = self._init_optimizer(steps_per_epoch)
        self.criterion = nn.MSELoss()

    def _build_model(self, args):
        return SimVP_Model(**args).to(self.device)

    def _predict(self, batch_x, batch_y=None, **kwargs):
        """Forward the model"""
        if self.args.aft_seq_length == self.args.pre_seq_length:
            pred_y = self.model(batch_x)
        elif self.args.aft_seq_length < self.args.pre_seq_length:
            pred_y = self.model(batch_x)
            pred_y = pred_y[:, :self.args.aft_seq_length]
        elif self.args.aft_seq_length > self.args.pre_seq_length:
            pred_y = []
            d = self.args.aft_seq_length // self.args.pre_seq_length
            m = self.args.aft_seq_length % self.args.pre_seq_length
            
            cur_seq = batch_x.clone()
            for _ in range(d):
                cur_seq = self.model(cur_seq)
                pred_y.append(cur_seq)

            if m != 0:
                cur_seq = self.model(cur_seq)
                pred_y.append(cur_seq[:, :m])
            
            pred_y = torch.cat(pred_y, dim=1)
        return pred_y

    def train_one_epoch(self, runner, train_loader, epoch, num_updates, eta=None, **kwargs):
        """Train the model with train_loader."""
        data_time_m = AverageMeter()
        losses_m = AverageMeter()
        self.model.train()
        if self.by_epoch:
            self.scheduler.step(epoch)
        train_pbar = tqdm(train_loader) if self.rank == 0 else train_loader

        end = time.time()
        for batch_x, batch_y in train_pbar:
            data_time_m.update(time.time() - end)
            self.model_optim.zero_grad()

            if not self.args.use_prefetcher:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            runner.call_hook('before_train_iter')

            with self.amp_autocast():
                pred_y = self._predict(batch_x)
                loss = self.criterion(pred_y, batch_y) 
                # loss = 0.5 * nn.L1Loss()(pred_y, batch_y) + 0.5 * SSIM_loss(pred_y.flatten(0,1), batch_y.flatten(0,1))

                # loss_mse = ((pred_y - batch_y)**2).mean() 
                # loss_freq = frequency_loss(pred_y, batch_y)
                # loss = (1-self.args.alpha) * loss_mse + self.args.alpha * loss_freq  

            if not self.dist:
                losses_m.update(loss.item(), batch_x.size(0))

            if self.loss_scaler is not None:
                if torch.any(torch.isnan(loss)) or torch.any(torch.isinf(loss)):
                    raise ValueError("Inf or nan loss value. Please use fp32 training!")
                self.loss_scaler(
                    loss, self.model_optim,
                    clip_grad=self.args.clip_grad, clip_mode=self.args.clip_mode,
                    parameters=self.model.parameters())
            else:
                loss.backward()
                self.clip_grads(self.model.parameters())
                self.model_optim.step()

            torch.cuda.synchronize()
            num_updates += 1

            if self.dist:
                losses_m.update(reduce_tensor(loss), batch_x.size(0))

            if not self.by_epoch:
                self.scheduler.step()
            runner.call_hook('after_train_iter')
            runner._iter += 1

            if self.rank == 0:
                log_buffer = 'train loss: {:.4f}'.format(loss.item())
                log_buffer += ' | data time: {:.4f}'.format(data_time_m.avg)
                train_pbar.set_description(log_buffer)

            end = time.time()  # end for

        if hasattr(self.model_optim, 'sync_lookahead'):
            self.model_optim.sync_lookahead()

        return num_updates, losses_m, eta
