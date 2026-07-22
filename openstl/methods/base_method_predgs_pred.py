from typing import Dict, List, Union
import numpy as np
import torch.nn as nn
import os
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch
from torch.nn.parallel import DistributedDataParallel as NativeDDP
from contextlib import suppress
from timm.utils import NativeScaler
from timm.utils.agc import adaptive_clip_grad

from openstl.core import metric
# from openstl.core.optim_scheduler import get_optim_scheduler # 是这句代码写死了导致的错误
# from openstl.core.optim_scheduler_predgs import get_optim_scheduler # 可以写绝对的，也可以写相对的
from openstl.core import get_optim_scheduler

from openstl.utils import gather_tensors_batch, get_dist_info, ProgressBar
import math
import cv2
# from openstl.modules import VectorizedGaussianRendererCuda

has_native_amp = False
try:
    if getattr(torch.cuda.amp, 'autocast') is not None:
        has_native_amp = True
except AttributeError:
    pass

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
    
def save_one_image(tensor, name, save_dir):
    tensor = tensor[0].detach().cpu().numpy() 
    # tensor = tensor[0].detach().cpu().numpy()  # [T, C, H, W]
    T, C, H, W = tensor.shape
    for c in range(C):
        # frames = [np.clip(tensor[t, c], 0, 1) for t in range(T)]  # list of [H, W]
        frames = [tensor[t, c] for t in range(T)] 
        concat_image = np.concatenate(frames, axis=1)  # 拼成 [H, T*W]
        plt.figure(figsize=(T * 2, 2))
        plt.imshow(concat_image, cmap='viridis')
        plt.axis('off')
        plt.savefig(os.path.join(save_dir, f"{name}_c{c}.png"), bbox_inches='tight', pad_inches=0.05)
        plt.close()

def render_one_image(tensor, data_loader, renderer):
    tensor_denorm = tensor * data_loader.dataset.std.to(tensor.device)+ data_loader.dataset.mean.to(tensor.device)
    coords, scale, rotation, color = tensor_denorm[:,:,:,:2], tensor_denorm[:,:,:,2:4],tensor_denorm[:,:,:,4:5],tensor_denorm[:,:,:,5:]
    img_vis = renderer(coords, scale, rotation.squeeze(-1), color)
    return img_vis

class Base_method(object):
    """Base Method.

    This class defines the basic functions of a video prediction (VP)
    method training and testing. Any VP method that inherits this class
    should at least define its own `train_one_epoch`, `vali_one_epoch`,
    and `test_one_epoch` function.

    """

    def __init__(self, args, device, steps_per_epoch):
        super(Base_method, self).__init__()
        self.args = args
        self.dist = args.dist
        self.device = device
        self.config = args.__dict__
        self.criterion = None
        self.model_optim = None
        self.scheduler = None
        if self.dist:
            self.rank, self.world_size = get_dist_info()
            assert self.rank == int(device.split(':')[-1])
        else:
            self.rank, self.world_size = 0, 1
        self.clip_value = self.args.clip_grad
        self.clip_mode = self.args.clip_mode if self.clip_value is not None else None
        # setup automatic mixed-precision (AMP) loss scaling and op casting
        self.amp_autocast = suppress  # do nothing
        self.loss_scaler = None
        # setup metrics
        if 'weather' in self.args.dataname:
            self.metric_list, self.spatial_norm = ['mse', 'rmse', 'mae'], True
        elif 'sevir' in self.args.dataname:
            self.metric_list, self.spatial_norm = ['csi'], False
        elif 'kth' in self.args.dataname:
            self.metric_list, self.spatial_norm = ['psnr','ssim'], False
        elif 'human' in self.args.dataname:
            self.metric_list, self.spatial_norm = ['psnr','ssim'], False
        else:
            self.metric_list, self.spatial_norm = ['mse', 'mae'], False


    def _build_model(self, **kwargs):
        raise NotImplementedError

    def _init_optimizer(self, steps_per_epoch):
        return get_optim_scheduler(self.args, self.args.epoch, self.model, steps_per_epoch)

    def _init_distributed(self):
        """Initialize DDP training"""
        if self.args.fp16 and has_native_amp:
            self.amp_autocast = torch.cuda.amp.autocast
            self.loss_scaler = NativeScaler()
            if self.rank == 0:
               print('Using native PyTorch AMP. Training in mixed precision (fp16).')
        else:
            print('AMP not enabled. Training in float32.')
        self.model = NativeDDP(self.model, device_ids=[self.rank],
                               broadcast_buffers=self.args.broadcast_buffers,
                               find_unused_parameters=self.args.find_unused_parameters)

    def train_one_epoch(self, runner, train_loader, **kwargs): 
        """Train the model with train_loader.

        Args:
            runner: the trainer of methods.
            train_loader: dataloader of train.
        """
        raise NotImplementedError

    def _predict(self, batch_x, batch_y, train=True, **kwargs):
        """Forward the model.

        Args:
            batch_x, batch_y: testing samples and groung truth.
        """
        raise NotImplementedError

    def _dist_forward_collect(self, data_loader, length=None, gather_data=False, save_images=False, save_indices=None,epoch=None):
        """Forward and collect predictios in a distributed manner.

        Args:
            data_loader: dataloader of evaluation.
            length (int): Expected length of output arrays.
            gather_data (bool): Whether to gather raw predictions and inputs.

        Returns:
            results_all (dict(np.ndarray)): The concatenated outputs.
        """
        # preparation
        results = []
        length = len(data_loader.dataset) if length is None else length
        if self.rank == 0:
            prog_bar = ProgressBar(len(data_loader))

        # loop
        global_offset = 0
        for idx, (batch_x, batch_y) in enumerate(data_loader):
            if idx == 0:
                part_size = batch_x.shape[0]
            with torch.no_grad():
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                y_final, y_base, delta_y = self._predict(batch_x)
                # 这里是dist
                # loss = self.criterion(x_pred, batch_y) + self.criterion(x_recon, batch_x)
                # loss = self.criterion(x_pred, batch_y)
                loss = (1-self.args.alpha) * nn.L1Loss()(y_final, batch_y) +  self.args.alpha * SSIM_loss(y_final.flatten(0,1), batch_y.flatten(0,1))
                                    
                # 如果需要保存图片，且当前 batch 包含我们要的索引
                if save_images and save_indices:
                    for i in range(self.args.val_batch_size):
                        global_idx = global_offset + i
                        if global_idx in save_indices:
                            # 对应样本
                            # yi = y_final   # [T,C,H,W]
                            # yb = y_base
                            # yd = delta_y
                            # 保存，文件名加上全局下标
                            save_dir = None
                            if save_images and epoch is not None:
                                save_dir = os.path.join("vis_dirs", self.args.ex_name, f"epoch_{epoch}", f"idx_{global_idx}")
                                os.makedirs(save_dir, exist_ok=True)
                            save_one_image(y_final, f"yfinal_{global_idx}", save_dir)
                            save_one_image(y_base, f"ybase_{global_idx}", save_dir)
                            save_one_image(delta_y, f"deltay_{global_idx}", save_dir)

                global_offset += self.args.val_batch_size


            if gather_data:
                    results.append(dict(zip(['inputs', 'preds', 'trues'],
                                            [batch_x.cpu().numpy(), y_final.cpu().numpy(), batch_y.cpu().numpy()])))
            else:
                eval_res, _ = metric(
                    # x_pred.cpu().numpy(), batch_y.cpu().numpy(),
                    y_final.cpu().numpy(), batch_y.cpu().numpy(),
                    data_loader.dataset.mean, data_loader.dataset.std,
                    # mean=None, std=None,
                    metrics=self.metric_list, spatial_norm=self.spatial_norm, return_log=False)
                eval_res['loss'] = loss.cpu().numpy()

                for k, v in eval_res.items():
                # 把标量或数组都统一转成 numpy 数组，再 reshape(1,)
                    eval_res[k] = np.array(v).reshape(1)
                results.append(eval_res)

            if self.args.empty_cache:
                torch.cuda.empty_cache()
            if self.rank == 0:
                prog_bar.update()

        # post gather tensors
        results_all = {}
        for k in results[0].keys():
            results_cat = np.concatenate([batch[k] for batch in results], axis=0)
            # gether tensors by GPU (it's no need to empty cache)
            results_gathered = gather_tensors_batch(results_cat, part_size=min(part_size*8, 16))
            results_strip = np.concatenate(results_gathered, axis=0)[:length]
            results_all[k] = results_strip
        return results_all

    def _nondist_forward_collect(self, data_loader, length=None, gather_data=False, save_images=False, save_indices=None,epoch=None):
            """Forward and collect predictions, saving only the first sample of the first batch if needed."""
            results = []
            prog_bar = ProgressBar(len(data_loader))
            length = len(data_loader.dataset) if length is None else length

            # Compose save_dir from args.ex_name and epoch
            # save_dir = None
            # if save_images and epoch is not None:
            #     save_dir = os.path.join("vis_dirs", self.args.ex_name, f"epoch_{epoch}")
            #     os.makedirs(save_dir, exist_ok=True)
            global_offset = 0
            for idx, (batch_x, batch_y) in enumerate(data_loader):
                with torch.no_grad():
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    y_final, y_base, delta_y = self._predict(batch_x)
                    # Vali loss is MSE so it's directly comparable with the
                    # paper's reported val MSE (and with vanilla baselines
                    # whose vali loss is also MSE via base_method.py).
                    # Train loss remains (1-alpha)*L1 + alpha*SSIM.
                    loss = self.criterion(y_final, batch_y)
                    # loss = (1-self.args.alpha) * nn.L1Loss()(y_final, batch_y) +  self.args.alpha * SSIM_loss(y_final.flatten(0,1), batch_y.flatten(0,1))

                    
                    # 如果需要保存图片，且当前 batch 包含我们要的索引
                    if save_images and save_indices:
                        for i in range(self.args.val_batch_size):
                            global_idx = global_offset + i
                            if global_idx in save_indices:
                                # 对应样本
                                # yi = y_final   # [T,C,H,W]
                                # yb = y_base
                                # yd = delta_y
                                # 保存，文件名加上全局下标
                                save_dir = None
                                if save_images and epoch is not None:
                                    save_dir = os.path.join("vis_dirs", self.args.ex_name, f"epoch_{epoch}", f"idx_{global_idx}")
                                    os.makedirs(save_dir, exist_ok=True)
                                save_one_image(y_final, f"yfinal_{global_idx}", save_dir)
                                save_one_image(y_base, f"ybase_{global_idx}", save_dir)
                                save_one_image(delta_y, f"deltay_{global_idx}", save_dir)

                    global_offset += self.args.val_batch_size


                if gather_data:
                    results.append(dict(zip(['inputs', 'preds', 'trues'],
                                            [batch_x.cpu().numpy(), y_final.cpu().numpy(), batch_y.cpu().numpy()])))
                    # results.append(dict(zip(['inputs', 'preds', 'trues'],
                    #                         [batch_x.cpu().numpy(), x_pred.cpu().numpy(), batch_y.cpu().numpy()])))
                else:
                    eval_res, _ = metric(
                        # x_pred.cpu().numpy(), batch_y.cpu().numpy(),
                        y_final.cpu().numpy(), batch_y.cpu().numpy(),
                        data_loader.dataset.mean, data_loader.dataset.std,
                        # mean=None, std=None,
                        metrics=self.metric_list, spatial_norm=self.spatial_norm, return_log=False)
                    eval_res['loss'] = loss.cpu().numpy()

                    for k, v in eval_res.items():
                    # 把标量或数组都统一转成 numpy 数组，再 reshape(1,)
                        eval_res[k] = np.array(v).reshape(1)
                    results.append(eval_res)

                    # for k in eval_res.keys():
                    #     eval_res[k] = eval_res[k].reshape(1)
                    # results.append(eval_res)

                prog_bar.update(1)
                if self.args.empty_cache:
                    torch.cuda.empty_cache()

            results_all = {}
            for k in results[0].keys():
                results_all[k] = np.concatenate([batch[k] for batch in results], axis=0)
                
            return results_all

    # def _nondist_forward_collect(self, data_loader, length=None, gather_data=False, save_images=False, epoch=None):
    #     """Forward and collect predictions, saving only the first sample of the first batch if needed."""
    #     results = []
    #     prog_bar = ProgressBar(len(data_loader))
    #     length = len(data_loader.dataset) if length is None else length

    #     # Compose save_dir from args.ex_name and epoch
    #     save_dir = None
    #     if save_images and epoch is not None:
    #         save_dir = os.path.join("vis_dirs", self.args.ex_name, f"epoch_{epoch}")
    #         os.makedirs(save_dir, exist_ok=True)

    #     for idx, (batch_x, batch_y) in enumerate(data_loader):
    #         with torch.no_grad():
    #             batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
    #             y_final, y_base, delta_y = self._predict(batch_x)
    #             # loss = self.criterion(y_final, batch_y)
    #             loss = nn.L1Loss()(y_final, batch_y) + SSIM_loss(y_final.flatten(0,1), batch_y.flatten(0,1))
    #             # loss = self.criterion(y_final, batch_y)
    #             # loss = self.criterion(y_final, batch_y) + self.args.alpha * self.criterion(delta_y, batch_y - y_base)
    #             # x_recon, x_pred = self._predict(batch_x, batch_y) 
    #             # x_pred = self._predict(batch_x) 
    #             # coords, scale, rotation, color = x_recon[0], x_recon[1], x_recon[2], x_recon[3]

    #             # loss =  coords_diff.pow(2).mean() + scale_diff.pow(2).mean() + rotation_diff.pow(2).mean() + color_diff.pow(2).mean()
    #             # loss1 = coords_diff.pow(2).mean() + scale_diff.pow(2).mean() + rotation_diff.pow(2).mean() + color_diff.pow(2).mean()
    #             # loss2 = abs(coords_diff).mean() + bs(scale_diff).mean() + bs(rotation_diff).mean() + bs(color_diff).mean()
    #             # loss = loss1 + loss2
    #             # loss = coords_diff.pow(2).mean() + 2.5*scale_diff.pow(2).mean() + 2.5*rotation_diff.pow(2).mean() + 5*color_diff.pow(2).mean()
    #             # loss_smooth = coords_diff.pow(2).mean() + scale_diff.pow(2).mean() + rotation_diff.pow(2).mean() + color_diff.pow(2).mean()
    #             # loss_smooth = coords_diff.pow(2).mean() + 2.5*scale_diff.pow(2).mean() + 2.5*rotation_diff.pow(2).mean() + 5*color_diff.pow(2).mean()
    #             # coords_p, scale_p, rotation_p, color_p = x_recon[0], x_recon[1], x_recon[2], x_recon[3]
    #             # # coords_p: [B, T, N, 2]
    #             # coords_diff = coords_p[:,1:,:,:] - coords_p[:,:-1,:,:]       # [B, T-1, N, 2]
    #             # scale_diff = scale_p[:,1:,:,:] - scale_p[:,:-1,:,:]
    #             # rotation_diff = rotation_p[:,1:,:] - rotation_p[:,:-1,:]
    #             # color_diff = color_p[:,1:,:,:] - color_p[:,:-1,:,:]
    #             # B,T,N,C=color_p.shape
    #             # p = color_p / (color_p.sum(dim=2, keepdim=True) + 1e-6)
    #             # # entropy = - (p * torch.log(p + 1e-6)).sum(dim=2).mean()  # 越大越均匀
    #             # log_p = torch.log(p + 1e-8)
    #             # kl_div = (p * (log_p + math.log(N))).sum(dim=2).mean()  # D_KL(p||uniform)
    #             # loss_smooth = kl_div  # 惩罚低熵

    #             # loss_smooth = coords_diff.pow(2).mean() + scale_diff.pow(2).mean() + rotation_diff.pow(2).mean() + color_diff.pow(2).mean()

    #             # loss = self.criterion(x_pred, batch_y) + self.criterion(x_recon, batch_x)
    #             # loss = self.criterion(x_pred, batch_y) + nn.L1Loss()(x_pred, batch_y) + SSIM_loss(x_pred.flatten(0,1), batch_y.flatten(0,1))
    #             # loss = self.criterion(x_pred, batch_y)
    #             # loss = (1-self.args.alpha) * nn.L1Loss()(x_pred, batch_y) + self.args.alpha * SSIM_loss(x_pred.flatten(0,1), batch_y.flatten(0,1))
    #             # loss = self.criterion(x_pred, batch_y) + nn.L1Loss()(x_pred, batch_y)
    #             # loss = self.criterion(x_pred, batch_y) + self.args.alpha * loss_smooth
    #             # loss = self.criterion(x_pred, batch_y) + self.args.alpha * nn.L1Loss()(x_pred, batch_y)


    #         if save_images and save_dir is not None and idx == 0:
    #             save_one_image(y_final, "yfinal", save_dir)
    #             save_one_image(y_base, "ybase", save_dir)
    #             save_one_image(delta_y, "deltay", save_dir)
    #             # save_one_image(batch_x, "x_input", save_dir)
    #             # save_one_image(x_recon, "x_recon", save_dir)
    #             # save_one_image(abs(x_recon-batch_x), "error", save_dir)
    #             # x_pred_vis = render_one_image(x_pred, data_loader, self.renderer)
    #             # y_gt_vis = render_one_image(batch_y, data_loader, self.renderer)
    #             # data_loader.dataset.mean, data_loader.dataset.std
    #             # save_one_image(y_gt_vis, "batch_y", save_dir)
    #             # save_one_image(x_pred_vis, "y_pred", save_dir)
    #             # save_one_image(abs(y_gt_vis-x_pred_vis), "error", save_dir)
    #             # save_one_image(batch_y, "batch_y", save_dir)
    #             # save_one_image(pred_vis, "y_pred", save_dir)
    #             # save_one_image(abs(x_pred-batch_y), "error", save_dir)

    #         if gather_data:
    #             results.append(dict(zip(['inputs', 'preds', 'trues'],
    #                                     [batch_x.cpu().numpy(), y_final.cpu().numpy(), batch_y.cpu().numpy()])))
    #             # results.append(dict(zip(['inputs', 'preds', 'trues'],
    #             #                         [batch_x.cpu().numpy(), x_pred.cpu().numpy(), batch_y.cpu().numpy()])))
    #         else:
    #             eval_res, _ = metric(
    #                 # x_pred.cpu().numpy(), batch_y.cpu().numpy(),
    #                 y_final.cpu().numpy(), batch_y.cpu().numpy(),
    #                 data_loader.dataset.mean, data_loader.dataset.std,
    #                 # mean=None, std=None,
    #                 metrics=self.metric_list, spatial_norm=self.spatial_norm, return_log=False)
    #             eval_res['loss'] = loss.cpu().numpy()
    #             for k in eval_res.keys():
    #                 eval_res[k] = eval_res[k].reshape(1)
    #             results.append(eval_res)

    #         prog_bar.update(1)
    #         if self.args.empty_cache:
    #             torch.cuda.empty_cache()

    #     results_all = {}
    #     for k in results[0].keys():
    #         results_all[k] = np.concatenate([batch[k] for batch in results], axis=0)
    #     return results_all

    def vali_one_epoch(self, runner, epoch, vali_loader, **kwargs):
        """Evaluate the model with val_loader.

        Args:
            runner: the trainer of methods.
            val_loader: dataloader of validation.

        Returns:
            list(tensor, ...): The list of predictions and losses.
            eval_log(str): The string of metrics.
        """
        self.model.eval()
        if self.dist and self.world_size > 1:
            save_inds = [5, 50, 100]
            results = self._dist_forward_collect(
                data_loader=vali_loader,
                length=len(vali_loader.dataset),
                gather_data=False,
                save_images=True,
                save_indices=save_inds,
                epoch=epoch  # 当前 epoch 数
            )
            # results = self._dist_forward_collect(vali_loader, len(vali_loader.dataset), gather_data=False)
        else:
            # results = self._nondist_forward_collect(vali_loader, len(vali_loader.dataset), gather_data=False)

            # results = self._nondist_forward_collect(
            #     data_loader=vali_loader,
            #     length=len(vali_loader.dataset),
            #     gather_data=False,
            #     save_images=True,
            #     epoch=epoch  # 当前 epoch 数
            # )
            save_inds = [5, 50, 100]
            results = self._nondist_forward_collect(
                data_loader=vali_loader,
                length=len(vali_loader.dataset),
                gather_data=False,
                save_images=True,
                save_indices=save_inds,
                epoch=epoch  # 当前 epoch 数
            )
            
        eval_log = ""
        for k, v in results.items():
            v = v.mean()
            if k != "loss":
                eval_str = f"{k}:{v.mean()}" if len(eval_log) == 0 else f", {k}:{v.mean()}"
                eval_log += eval_str

        return results, eval_log

    def test_one_epoch(self, runner, test_loader, **kwargs):
        """Evaluate the model with test_loader.

        Args:
            runner: the trainer of methods.
            test_loader: dataloader of testing.

        Returns:
            list(tensor, ...): The list of inputs and predictions.
        """
        self.model.eval()
        if self.dist and self.world_size > 1:
            results = self._dist_forward_collect(test_loader, gather_data=True)
        else:
            results = self._nondist_forward_collect(test_loader, gather_data=True)

        return results

    def current_lr(self) -> Union[List[float], Dict[str, List[float]]]:
        """Get current learning rates.

        Returns:
            list[float] | dict[str, list[float]]: Current learning rates of all
            param groups. If the runner has a dict of optimizers, this method
            will return a dict.
        """
        lr: Union[List[float], Dict[str, List[float]]]
        if isinstance(self.model_optim, torch.optim.Optimizer):
            lr = [group['lr'] for group in self.model_optim.param_groups]
        elif isinstance(self.model_optim, dict):
            lr = dict()
            for name, optim in self.model_optim.items():
                lr[name] = [group['lr'] for group in optim.param_groups]
        else:
            raise RuntimeError(
                'lr is not applicable because optimizer does not exist.')
        return lr

    def clip_grads(self, params, norm_type: float = 2.0):
        """ Dispatch to gradient clipping method

        Args:
            parameters (Iterable): model parameters to clip
            value (float): clipping value/factor/norm, mode dependant
            mode (str): clipping mode, one of 'norm', 'value', 'agc'
            norm_type (float): p-norm, default 2.0
        """
        if self.clip_mode is None:
            return
        if self.clip_mode == 'norm':
            torch.nn.utils.clip_grad_norm_(params, self.clip_value, norm_type=norm_type)
        elif self.clip_mode == 'value':
            torch.nn.utils.clip_grad_value_(params, self.clip_value)
        elif self.clip_mode == 'agc':
            adaptive_clip_grad(params, self.clip_value, norm_type=norm_type)
        else:
            assert False, f"Unknown clip mode ({self.clip_mode})."
