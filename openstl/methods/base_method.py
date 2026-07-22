from typing import Dict, List, Union
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.nn.parallel import DistributedDataParallel as NativeDDP
from contextlib import suppress
from timm.utils import NativeScaler
from timm.utils.agc import adaptive_clip_grad

from openstl.core import metric
from openstl.core.optim_scheduler import get_optim_scheduler
from openstl.utils import gather_tensors_batch, get_dist_info, ProgressBar

has_native_amp = False
try:
    if getattr(torch.cuda.amp, 'autocast') is not None:
        has_native_amp = True
except AttributeError:
    pass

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
        return get_optim_scheduler(
            self.args, self.args.epoch, self.model, steps_per_epoch)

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

    def diff_div_reg(self, pred_y, batch_y, tau=0.1, eps=1e-12):
        """Default no-op regularizer for methods that don't use the TAU-style
        differential divergence loss. TAU/PredGS override this with the real
        implementation. Required because base_method._nondist_forward_collect
        calls self.diff_div_reg(...) unconditionally during validation.
        """
        return 0.0

    def _predict(self, batch_x, batch_y, **kwargs):
        """Forward the model.

        Args:
            batch_x, batch_y: testing samples and groung truth.
        """
        raise NotImplementedError

    def _dist_forward_collect(self, data_loader, length=None, gather_data=False):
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
        for idx, (batch_x, batch_y) in enumerate(data_loader):
            if idx == 0:
                part_size = batch_x.shape[0]
            with torch.no_grad():
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                # pred_y = self._predict(batch_x, batch_y)
                # loss = nn.L1Loss()(pred_y, batch_y) + SSIM_loss(pred_y.flatten(0,1), batch_y.flatten(0,1))
                # 不需要改这里！！！


            if gather_data:  # return raw datas
                results.append(dict(zip(['inputs', 'preds', 'trues'],
                                        [batch_x.cpu().numpy(), pred_y.cpu().numpy(), batch_y.cpu().numpy()])))
            else:  # return metrics
                eval_res, _ = metric(pred_y.cpu().numpy(), batch_y.cpu().numpy(),
                                     data_loader.dataset.mean, data_loader.dataset.std,
                                     metrics=self.metric_list, spatial_norm=self.spatial_norm, return_log=False)
                eval_res['loss'] = self.criterion(pred_y, batch_y).cpu().numpy()
                # eval_res['loss'] = loss.cpu().numpy()
                for k in eval_res.keys():
                    eval_res[k] = eval_res[k].reshape(1)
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

    def _nondist_forward_collect(self, data_loader, length=None, gather_data=False):
        """Forward and collect predictios.

        Args:
            data_loader: dataloader of evaluation.
            length (int): Expected length of output arrays.
            gather_data (bool): Whether to gather raw predictions and inputs.

        Returns:
            results_all (dict(np.ndarray)): The concatenated outputs.
        """
        # preparation
        results = []
        prog_bar = ProgressBar(len(data_loader))
        length = len(data_loader.dataset) if length is None else length

        # loop
        for idx, (batch_x, batch_y) in enumerate(data_loader):
            with torch.no_grad():
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                pred_y = self._predict(batch_x, batch_y)
                # loss = self.criterion(pred_y, batch_y) 
                loss = self.criterion(pred_y, batch_y) + self.args.alpha * self.diff_div_reg(pred_y, batch_y)
                # loss = 0.5 * nn.L1Loss()(pred_y, batch_y) + 0.5 * SSIM_loss(pred_y.flatten(0,1), batch_y.flatten(0,1))

            if gather_data:  # return raw datas
                results.append(dict(zip(['inputs', 'preds', 'trues'],
                                        [batch_x.cpu().numpy(), pred_y.cpu().numpy(), batch_y.cpu().numpy()])))
            else:  # return metrics
                eval_res, _ = metric(pred_y.cpu().numpy(), batch_y.cpu().numpy(),
                                     data_loader.dataset.mean, data_loader.dataset.std,
                                     metrics=self.metric_list, spatial_norm=self.spatial_norm, return_log=False)
                # loss_mse = ((pred_y - batch_y)**2).mean()
                # loss_freq = frequency_loss(pred_y, batch_y)
                # loss = (1-self.args.alpha) * loss_mse + self.args.alpha * loss_freq  
                eval_res['loss'] = loss.cpu().numpy()
                # eval_res['loss'] = self.criterion(pred_y, batch_y).cpu().numpy()
                # for k in eval_res.keys():
                #     eval_res[k] = eval_res[k].reshape(1)
                for k, v in eval_res.items():
                    # 把标量或数组都统一转成 numpy 数组，再 reshape(1,)
                    eval_res[k] = np.array(v).reshape(1)
                results.append(eval_res)

            prog_bar.update()
            if self.args.empty_cache:
                torch.cuda.empty_cache()

        # post gather tensors
        results_all = {}
        for k in results[0].keys():
            results_all[k] = np.concatenate([batch[k] for batch in results], axis=0)
        return results_all

    def vali_one_epoch(self, runner, epoch=None, vali_loader=None, **kwargs):
        """Evaluate the model with val_loader.

        Args:
            runner: the trainer of methods.
            epoch: current epoch index (accepted for compatibility with
                base_method_predgs_pred.vali_one_epoch signature; unused here).
            val_loader: dataloader of validation.

        Returns:
            list(tensor, ...): The list of predictions and losses.
            eval_log(str): The string of metrics.
        """
        # Backward-compat: old callers pass (runner, vali_loader). When called
        # that way, epoch ends up holding the loader; remap.
        if vali_loader is None and not isinstance(epoch, (int, type(None))):
            vali_loader = epoch
            epoch = None
        self.model.eval()
        if self.dist and self.world_size > 1:
            results = self._dist_forward_collect(vali_loader, len(vali_loader.dataset), gather_data=False)
        else:
            results = self._nondist_forward_collect(vali_loader, len(vali_loader.dataset), gather_data=False)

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
