import time
import torch
import torch.nn as nn
from tqdm import tqdm
from timm.utils import AverageMeter
import torch.nn.functional as F

from openstl.models import PredGS_Model
from openstl.utils import reduce_tensor
from .base_method_predgs_pred import Base_method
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


class PredGS(Base_method):
    def __init__(self, args, device, steps_per_epoch):
        Base_method.__init__(self, args, device, steps_per_epoch)
        self.model = self._build_model(self.config)
        self.model_optim, self.scheduler, self.by_epoch = self._init_optimizer(steps_per_epoch)
        self.criterion = nn.MSELoss()
        # self.criterion = nn.L1Loss()

    def _build_model(self, args):
        return PredGS_Model(**args).to(self.device)

    def diff_div_reg(self, pred_y, batch_y, tau=0.1, eps=1e-12):
        B, T, C = pred_y.shape[:3]
        if T <= 2:  return 0
        gap_pred_y = (pred_y[:, 1:] - pred_y[:, :-1]).reshape(B, T-1, -1)
        gap_batch_y = (batch_y[:, 1:] - batch_y[:, :-1]).reshape(B, T-1, -1)
        softmax_gap_p = F.softmax(gap_pred_y / tau, -1)
        softmax_gap_b = F.softmax(gap_batch_y / tau, -1)
        loss_gap = softmax_gap_p * \
            torch.log(softmax_gap_p / (softmax_gap_b + eps) + eps)
        return loss_gap.mean()

    # def _predict(self, batch_x, batch_y=None, **kwargs):
    #     """Forward the model""" 
    #     y_final, y_base, delta_y = self.model(batch_x)
    #     # loss, pred_y = self.model(batch_x, batch_y, train=train)
    #     return y_final, y_base, delta_y
    def _predict(self, batch_x, batch_y=None, **kwargs):
        """Forward the model with support for variable prediction lengths"""
        if self.args.aft_seq_length == self.args.pre_seq_length:
            y_final, y_base, delta_y = self.model(batch_x)

        elif self.args.aft_seq_length < self.args.pre_seq_length:
            y_final, y_base, delta_y = self.model(batch_x)
            y_final = y_final[:, :self.args.aft_seq_length]
            y_base = y_base[:, :self.args.aft_seq_length]
            delta_y = delta_y[:, :self.args.aft_seq_length]

        elif self.args.aft_seq_length > self.args.pre_seq_length:
            y_final_list, y_base_list, delta_y_list = [], [], []
            cur_seq = batch_x.clone()
            d = self.args.aft_seq_length // self.args.pre_seq_length
            m = self.args.aft_seq_length % self.args.pre_seq_length

            for _ in range(d):
                cur_y_final, cur_y_base, cur_delta_y = self.model(cur_seq)
                y_final_list.append(cur_y_final)
                y_base_list.append(cur_y_base)
                delta_y_list.append(cur_delta_y)
                cur_seq = cur_y_final  # assume autoregressive prediction

            if m != 0:
                cur_y_final, cur_y_base, cur_delta_y = self.model(cur_seq)
                y_final_list.append(cur_y_final[:, :m])
                y_base_list.append(cur_y_base[:, :m])
                delta_y_list.append(cur_delta_y[:, :m])

            y_final = torch.cat(y_final_list, dim=1)
            y_base = torch.cat(y_base_list, dim=1)
            delta_y = torch.cat(delta_y_list, dim=1)

        return y_final, y_base, delta_y
    
    # def _predict(self, batch_x, batch_y=None, **kwargs):
    #     """Forward the model with support for variable prediction lengths (recon + pred only)"""
    #     pre_len = self.args.pre_seq_length
    #     aft_len = self.args.aft_seq_length

    #     if aft_len == pre_len:
    #         x_recon, x_pred = self.model(batch_x)

    #     elif aft_len < pre_len:
    #         x_recon, x_pred = self.model(batch_x)
    #         x_pred = x_pred[:, :aft_len]

    #     elif aft_len > pre_len:
    #         pred_list = []
    #         cur_seq = batch_x.clone()

    #         d = aft_len // pre_len
    #         m = aft_len % pre_len

    #         for _ in range(d):
    #             _, cur_pred = self.model(cur_seq)
    #             pred_list.append(cur_pred)
    #             cur_seq = cur_pred  # 自回归更新

    #         if m != 0:
    #             _, cur_pred = self.model(cur_seq)
    #             pred_list.append(cur_pred[:, :m])

    #         x_recon, _ = self.model(batch_x)  # 初始输入的重建结果
    #         x_pred = torch.cat(pred_list, dim=1)

    #     return x_recon, x_pred

    def train_one_epoch(self, runner, train_loader, epoch, num_updates, eta=None, **kwargs):
        """Train the model with train_loader."""
        data_time_m = AverageMeter()
        losses_m = AverageMeter()
        self.model.train()
        if self.by_epoch:
            self.scheduler.step(epoch)
        train_pbar = tqdm(train_loader) if self.rank == 0 else train_loader

        end = time.time()
        # for batch_x, batch_y in train_pbar:
        for batch_x, batch_y in train_pbar:
            data_time_m.update(time.time() - end)
            self.model_optim.zero_grad()

            if not self.args.use_prefetcher:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            runner.call_hook('before_train_iter')

            with self.amp_autocast():
                y_final, y_base, delta_y = self._predict(batch_x)
                # x_recon, x_pred = self._predict(batch_x, batch_y)
                # x_recon, mask = self._predict(batch_x)
                # coords_p, scale_p, rotation_p, color_p = x_recon[0], x_recon[1], x_recon[2], x_recon[3]
                # coords_diff, scale_diff, rotation_diff, color_diff = x_recon[0], x_recon[1], x_recon[2], x_recon[3]
                # loss =  coords_diff.pow(2).mean() + scale_diff.pow(2).mean() + rotation_diff.pow(2).mean() + color_diff.pow(2).mean()
                # loss1 = coords_diff.pow(2).mean() + scale_diff.pow(2).mean() + rotation_diff.pow(2).mean() + color_diff.pow(2).mean()
                # loss2 = abs(coords_diff).mean() + bs(scale_diff).mean() + bs(rotation_diff).mean() + bs(color_diff).mean()
                # loss = loss1 + loss2
                # # coords_p: [B, T, N, 2]
                # coords_diff = coords_p[:,1:,:,:] - coords_p[:,:-1,:,:]       # [B, T-1, N, 2]
                # scale_diff = scale_p[:,1:,:,:] - scale_p[:,:-1,:,:]
                # rotation_diff = rotation_p[:,1:,:] - rotation_p[:,:-1,:]
                # color_diff = color_p[:,1:,:,:] - color_p[:,:-1,:,:]
                # loss_smooth = coords_diff.pow(2).mean() + scale_diff.pow(2).mean() + rotation_diff.pow(2).mean() + color_diff.pow(2).mean()
                # loss_smooth = coords_diff.pow(2).mean() + 2.5*scale_diff.pow(2).mean() + 2.5*rotation_diff.pow(2).mean() + 5*color_diff.pow(2).mean()
                # loss = coords_diff.pow(2).mean() + 2.5*scale_diff.pow(2).mean() + 2.5*rotation_diff.pow(2).mean() + 5*color_diff.pow(2).mean()
                # B,T,N,C=color_p.shape
                # p = color_p / (color_p.sum(dim=2, keepdim=True) + 1e-6)
                # # entropy = - (p * torch.log(p + 1e-6)).sum(dim=2).mean()  # 越大越均匀
                # log_p = torch.log(p + 1e-8)
                # kl_div = (p * (log_p + math.log(N))).sum(dim=2).mean()  # D_KL(p||uniform)
                # loss_smooth = kl_div  # 惩罚低熵
             # L2 平滑
                # loss += λ_smooth * loss_smooth
                # pred_y = self._predict(batch_x, batch_y)
                # loss = self.criterion(x_pred, batch_y) + self.criterion(x_recon, batch_x)
                ############# reconstruction #############
                # loss = self.criterion(x_recon, batch_x) 
                # loss = self.criterion(x_recon, batch_x) + nn.L1Loss()(x_recon, batch_x)
                # loss = self.criterion(x_recon, batch_x) + nn.L1Loss()(x_recon, batch_x) + SSIM_loss(x_recon.flatten(0,1), batch_x.flatten(0,1))
                # loss = (1-self.args.alpha) * nn.L1Loss()(x_recon, batch_x) + self.args.alpha * SSIM_loss(x_recon.flatten(0,1), batch_x.flatten(0,1))
                # loss = (1-self.args.alpha) * nn.L1Loss()(x_recon, batch_x) + self.args.alpha * SSIM_loss(x_recon.flatten(0,1), batch_x.flatten(0,1))
                # loss = combined_loss(x_recon, batch_x)
                ############# prediction #############
                # loss = self.criterion(x_pred, batch_y) + nn.L1Loss()(x_pred, batch_y) + SSIM_loss(x_pred.flatten(0,1), batch_y.flatten(0,1))
                # loss = self.criterion(x_pred, batch_y) 
                # loss = (1-self.args.alpha) * nn.L1Loss()(x_recon, batch_y) + self.args.alpha * SSIM_loss(x_recon.flatten(0,1), batch_y.flatten(0,1))
                # loss = self.criterion(x_pred, batch_y) + nn.L1Loss()(x_pred, batch_y)
                # loss = combined_loss(x_pred.flatten(0,1), batch_y.flatten(0,1))
                # loss = self.criterion(x_pred, batch_y) + self.args.alpha * loss_smooth
                # loss = self.criterion(x_pred, batch_y)
                # loss = self.criterion(x_pred, batch_y) + self.args.alpha * nn.L1Loss()(x_pred, batch_y)
                # loss = self.criterion(y_final, batch_y) + self.args.alpha * combined_loss(delta_y.flatten(0,1), (batch_y-y_base).flatten(0,1))
                # loss = self.criterion(y_final, batch_y)
                # loss = nn.L1Loss()(y_final, batch_y) + SSIM_loss(y_final.flatten(0,1), batch_y.flatten(0,1))
                loss = (1-self.args.alpha) * nn.L1Loss()(y_final, batch_y) +  self.args.alpha * SSIM_loss(y_final.flatten(0,1), batch_y.flatten(0,1))
                # Optional auxiliary backbone supervision (RNN
                # ablation): when args.aux_y_weight > 0, add a direct L1
                # supervision on the backbone output y_base. Gives the
                # recurrent backbone a clean gradient that does not flow
                # through the renderer; SimVP-backed PredGS runs leave
                # aux_y_weight unset (default 0) and behave identically.
                aux_y_w = float(getattr(self.args, 'aux_y_weight', 0.0) or 0.0)
                if aux_y_w > 0:
                    loss = loss + aux_y_w * nn.L1Loss()(y_base, batch_y)
                # loss = self.criterion(y_final, batch_y) + self.args.alpha * self.diff_div_reg(y_final, batch_y)
                # loss = self.criterion(y_final, batch_y)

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
                log_buffer = 'train loss: {:.4f}'.format(   loss.item())
                log_buffer += ' | data time: {:.4f}'.format(data_time_m.avg)
                train_pbar.set_description(log_buffer)

            end = time.time()  # end for

        if hasattr(self.model_optim, 'sync_lookahead'):
            self.model_optim.sync_lookahead()

        

        return num_updates, losses_m, eta
