import json
from torch import optim

from timm.optim.adafactor import Adafactor
from timm.optim.adahessian import Adahessian
from timm.optim.adamp import AdamP
from timm.optim.lookahead import Lookahead
try:
    from timm.optim.nadam import Nadam
except ImportError:
    from timm.optim.nadam import NAdamLegacy as Nadam
from timm.optim.nvnovograd import NvNovoGrad
try:
    from timm.optim.radam import RAdam
except ImportError:
    from timm.optim.radam import RAdamLegacy as RAdam
from timm.optim.rmsprop_tf import RMSpropTF
from timm.optim.sgdp import SGDP

from timm.scheduler.cosine_lr import CosineLRScheduler
from timm.scheduler.multistep_lr import MultiStepLRScheduler
from timm.scheduler.step_lr import StepLRScheduler
from timm.scheduler.tanh_lr import TanhLRScheduler

# from .optim_constant import optim_parameters

from openstl.core.optim_constant import optim_parameters
import torch
import torch.nn as nn
import argparse

def get_parameter_groups(model, weight_decay=1e-5, skip_list=(), get_num_layer=None, get_layer_scale=None):
    parameter_group_names = {}
    parameter_group_vars = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            group_name = "no_decay"
            this_weight_decay = 0.
        else:
            group_name = "decay"
            this_weight_decay = weight_decay
        if get_num_layer is not None:
            layer_id = get_num_layer(name)
            group_name = "layer_%d_%s" % (layer_id, group_name)
        else:
            layer_id = None

        if group_name not in parameter_group_names:
            if get_layer_scale is not None:
                scale = get_layer_scale(layer_id)
            else:
                scale = 1.

            parameter_group_names[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale,
            }
            parameter_group_vars[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale
            }

        parameter_group_vars[group_name]["params"].append(param)
        parameter_group_names[group_name]["params"].append(name)
    print("Param groups = %s" % json.dumps(parameter_group_names, indent=2))
    return list(parameter_group_vars.values())

def get_optim_scheduler(args, epoch, model, steps_per_epoch):
    opt_lower     = args.opt.lower()
    weight_decay  = args.weight_decay

    # 1) 构建 param_groups
    if getattr(args, 'lr_refine', None) is not None:
        refine_keys     = ('mu', 'scale', 'rot', 'alpha')
        backbone_params = []
        refine_params   = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in refine_keys):
                refine_params.append(p)
            else:
                backbone_params.append(p)
        param_groups = [
            {'params': backbone_params, 'lr': args.lr,         'weight_decay': weight_decay},
            {'params': refine_params,   'lr': args.lr_refine,  'weight_decay': weight_decay},
        ]
                # DEBUG: 确保 refine_params 真不为空
        # print(f"DEBUG: backbone {len(backbone_params)} params, refine {len(refine_params)} params")
    else:
        # fallback 原逻辑
        if args.filter_bias_and_bn:
            skip = model.no_weight_decay() if hasattr(model, 'no_weight_decay') else {}
            param_groups = get_parameter_groups(model, weight_decay, skip)
            weight_decay = 0.0
        else:
            param_groups = [
                {'params': model.parameters(), 'lr': args.lr, 'weight_decay': weight_decay}
            ]

    # 2) 取出公共的 opt_args（别再给 lr 了）
    opt_args = optim_parameters.get(opt_lower, {}).copy()
    if getattr(args, 'opt_eps', None)   is not None: opt_args['eps']   = args.opt_eps
    if getattr(args, 'opt_betas', None) is not None: opt_args['betas'] = args.opt_betas
    # weight_decay 在 group 里已指定，opt_args 里不必再传

    # 3. 选择优化器
    root = opt_lower.split('_')[-1]
    if root in ('sgd', 'nesterov'):
        opt_args.pop('eps', None)
        optimizer = optim.SGD(param_groups, momentum=args.momentum, nesterov=True, **opt_args)
    elif root == 'momentum':
        opt_args.pop('eps', None)
        optimizer = optim.SGD(param_groups, momentum=args.momentum, nesterov=False, **opt_args)
    elif root == 'adam':
        optimizer = optim.Adam(param_groups, **opt_args)
    elif root == 'adamw':
        optimizer = optim.AdamW(param_groups, **opt_args)
    elif root == 'nadam':
        optimizer = Nadam(param_groups, **opt_args)
    elif root == 'radam':
        optimizer = RAdam(param_groups, **opt_args)
    elif root == 'adamp':
        optimizer = AdamP(param_groups, wd_ratio=0.01, nesterov=True, **opt_args)
    elif root == 'sgdp':
        optimizer = SGDP(param_groups, momentum=args.momentum, nesterov=True, **opt_args)
    elif root == 'adadelta':
        optimizer = optim.Adadelta(param_groups, **opt_args)
    elif root == 'adafactor':
        if not args.lr: opt_args['lr'] = None
        optimizer = Adafactor(param_groups, **opt_args)
    elif root == 'adahessian':
        optimizer = Adahessian(param_groups, **opt_args)
    elif root == 'rmsprop':
        optimizer = optim.RMSprop(param_groups, alpha=0.9, momentum=args.momentum, **opt_args)
    elif root == 'rmsproptf':
        optimizer = RMSpropTF(param_groups, alpha=0.9, momentum=args.momentum, **opt_args)
    elif root == 'nvnovograd':
        optimizer = NvNovoGrad(param_groups, **opt_args)
    else:
        raise ValueError(f"Invalid optimizer: {args.opt}")

    if opt_lower.split('_')[0] == 'lookahead':
        optimizer = Lookahead(optimizer)

    # 4. 构造 scheduler
    sched_lower = args.sched.lower()
    total_steps = epoch * steps_per_epoch
    by_epoch = True

    if sched_lower == 'onecycle':
        max_lr = [args.lr, args.lr_refine] if getattr(args, 'lr_refine', None) is not None else args.lr
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=total_steps,
            final_div_factor=getattr(args, 'final_div_factor', 1e4)
        )
        by_epoch = False

    elif sched_lower == 'cosine':
        lr_scheduler = CosineLRScheduler(
            optimizer,
            t_initial=epoch,
            lr_min=args.min_lr,
            warmup_lr_init=args.warmup_lr,
            warmup_t=args.warmup_epoch,
            t_in_epochs=True,
            k_decay=getattr(args, 'lr_k_decay', 1.0)
        )

    elif sched_lower == 'tanh':
        lr_scheduler = TanhLRScheduler(
            optimizer,
            t_initial=epoch,
            lr_min=args.min_lr,
            warmup_lr_init=args.warmup_lr,
            warmup_t=args.warmup_epoch,
            t_in_epochs=True
        )

    elif sched_lower == 'step':
        lr_scheduler = StepLRScheduler(
            optimizer,
            decay_t=args.decay_epoch,
            decay_rate=args.decay_rate,
            warmup_lr_init=args.warmup_lr,
            warmup_t=args.warmup_epoch
        )

    elif sched_lower == 'multistep':
        lr_scheduler = MultiStepLRScheduler(
            optimizer,
            decay_t=args.decay_epoch,
            decay_rate=args.decay_rate,
            warmup_lr_init=args.warmup_lr,
            warmup_t=args.warmup_epoch
        )

    else:
        raise ValueError(f"Invalid scheduler: {args.sched}")

    return optimizer, lr_scheduler, by_epoch


import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import numpy as np
import math
from fvcore.nn import FlopCountAnalysis, flop_count_table
import time
from openstl.modules import VectorizedGaussianRendererCuda, VectorizedGaussianRenderer
from openstl.modules import init_points_weighted, init_points_grid, fetch_color_from_image, init_points_corners

from openstl.modules import (ConvSC, ConvNeXtSubBlock, ConvMixerSubBlock, GASubBlock, gInception_ST,
                             HorNetSubBlock, MLPMixerSubBlock, MogaSubBlock, PoolFormerSubBlock,
                             SwinSubBlock, UniformerSubBlock, VANSubBlock, ViTSubBlock, TAUSubBlock)


class PredGS_Model(nn.Module):
    def __init__(self, model_config, **kwargs):
        super().__init__()
        in_shape = (
            model_config['pre_seq'],
            model_config['num_channels'],
            model_config['height'],
            model_config['width'],
        )
        self.encoder = SimVP_Model(
            in_shape,
            hid_S=model_config['hid_S'],
            hid_T=model_config['hid_T'],
            N_S=model_config['N_S'],
            N_T=model_config['N_T'],
            model_type=model_config['model_type'],
            mlp_ratio=model_config['mlp_ratio'],
            drop=model_config['drop'],
            drop_path=model_config['drop_path'],
            spatio_kernel_enc=model_config['spatio_kernel_enc'],
            spatio_kernel_dec=model_config['spatio_kernel_dec'],
            num_points=model_config['refine_num_points'],
            downsample_rate=model_config['downsample_rate']
        )
        self.renderer = VectorizedGaussianRendererCuda(
            image_size=(model_config['height'], model_config['width']), kernel_size=model_config['kernel_size']
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(2*model_config['num_channels'], model_config['num_channels'], kernel_size=1),
        )

    def forward(self, video_seq):
        """
        Args:
            video_seq: Tensor[B, T, C, H, W]
        Returns: (x_recon, x_recon, x_recon)  三个相同张量以兼容老接口
        """
        # 1) SimVP_Model 输出
        coords, scale, rot, alpha, Y = self.encoder(video_seq)

        # color_y = fetch_color_from_image(Y , coords)

        # print(color_recon_y.shape)
        # print(x_recon.shape)
        # alpha_with_color = color_y * alpha

        x_recon = self.renderer(coords, scale, rot, alpha)
        # x_recon = self.renderer(coords, scale, rot, alpha_with_color)

        # x_recon = self.renderer(coords, scale, rot, alpha)
        B, T, C, H, W = Y.shape
        cat = torch.cat([Y, x_recon], dim=2)   # [B,T,2C,H,W]
        cat = cat.reshape(B*T, 2*C, H, W)      # [B*T,2C,H,W]
        fused = self.fuse(cat)                 # [B*T,  C,H,W]
        y_fuse = fused.reshape(B, T, C, H, W)  # [B,T,C,H,W]
        return y_fuse, Y, x_recon


class PredGS_Model(nn.Module):
    def __init__(self, model_config, **kwargs):
        super().__init__()
        in_shape = (
            model_config['pre_seq'],
            model_config['num_channels'],
            model_config['height'],
            model_config['width'],
        )
        self.encoder = SimVP_Model(
            in_shape,
            hid_S=model_config['hid_S'],
            hid_T=model_config['hid_T'],
            N_S=model_config['N_S'],
            N_T=model_config['N_T'],
            model_type=model_config['model_type'],
            mlp_ratio=model_config['mlp_ratio'],
            drop=model_config['drop'],
            drop_path=model_config['drop_path'],
            spatio_kernel_enc=model_config['spatio_kernel_enc'],
            spatio_kernel_dec=model_config['spatio_kernel_dec'],
            num_points=model_config['refine_num_points'],
            downsample_rate=model_config['downsample_rate']
        )

        self.renderer = VectorizedGaussianRendererCuda(
            image_size=(model_config['height'], model_config['width']),
            kernel_size=model_config['kernel_size']
        )

    def forward(self, video_seq):
        """
        Args:
            video_seq: Tensor[B, T, C, H, W]
        Returns: (x_recon, x_recon, x_recon)  三个相同张量以兼容老接口
        """
        # 1) SimVP_Model 输出
        coords, scale, rot, alpha, Y = self.encoder(video_seq)

        x_recon = self.renderer(coords, scale, rot, alpha)
        # y_pred = x_recon + Y
        # y_pred = x_recon
        # return y_pred, Y, x_recon
        return x_recon, Y, x_recon
        

class SimVP_Model(nn.Module):
    r"""SimVP Model

    Implementation of `SimVP: Simpler yet Better Video Prediction
    <https://arxiv.org/abs/2206.05099>`_.

    """

    def __init__(self, in_shape, hid_S=16, hid_T=256, N_S=4, N_T=4, model_type='gSTA',
                 mlp_ratio=8., drop=0.0, drop_path=0.0, spatio_kernel_enc=3,
                 spatio_kernel_dec=3, num_points=100, downsample_rate=1, act_inplace=True, **kwargs):
        super(SimVP_Model, self).__init__()
        T, C, H, W = in_shape  # T is pre_seq_length
        H_, W_ = int(H / 2**(N_S/2)), int(W / 2**(N_S/2))  # downsample 1 / 2**(N_S/2)
        act_inplace = False
        self.enc = Encoder(C, hid_S, N_S, spatio_kernel_enc, act_inplace=act_inplace)
        self.dec = Decoder(hid_S, C, N_S, spatio_kernel_dec, act_inplace=act_inplace)

        model_type = 'gsta' if model_type is None else model_type.lower()
        if model_type == 'incepu':
            self.hid = MidIncepNet(T*hid_S, hid_T, N_T)
        else:
            self.hid = MidMetaNet(T*hid_S, hid_T, N_T,
                input_resolution=(H_, W_), model_type=model_type,
                mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)

        self.downsample_rate = downsample_rate
        self.pool = nn.AdaptiveAvgPool2d((H//self.downsample_rate, W//self.downsample_rate))
        # self.pool = nn.AdaptiveMaxPool2d((H//self.downsample_rate, W//self.downsample_rate))
        # self.pool = nn.Conv2d(C, C, kernel_size=3, stride=self.downsample_rate, padding=1)

        flat_dim = C * H//self.downsample_rate * W//self.downsample_rate

         # self.downsample_resolution = 16
        # self.pool = nn.AdaptiveAvgPool2d((self.downsample_resolution,self.downsample_resolution))
        # flat_dim = C * self.downsample_resolution * self.downsample_resolution
        # flat_dim = C * H * W
        self.num_points = num_points
        self.mu    = nn.Linear(flat_dim, self.num_points*2)
        self.scale = nn.Linear(flat_dim, self.num_points*2)
        self.rot   = nn.Linear(flat_dim, self.num_points)
        self.alpha = nn.Linear(flat_dim, self.num_points * C)
        self._initialized = False

    def _init_mu_bias(self, x_first: torch.Tensor):
        img_np = x_first.detach().cpu().numpy() if x_first.ndim == 3 else x_first.cpu().numpy()
        # 1.init coords with brightest points
        # raw = init_points_weighted(img_np, self.num_points)  # [N,2] atanh coords
        # 2.init coords with grid points
        raw = init_points_grid(img_np, self.num_points)  # [N,2] atanh coords
        # 3.init coords with corners
        # raw = init_points_corners(img_np, self.num_points)  # [N,2] atanh coords

        bias = torch.from_numpy(raw).view(-1).to(self.mu.bias.device)
        with torch.no_grad():
            self.mu.weight.zero_()
            self.mu.bias.copy_(bias)
            self.scale.bias.zero_()
            self.rot.bias.zero_()
            self.alpha.bias.zero_()

    def forward(self, x_raw, **kwargs):
        B, T, C, H, W = x_raw.shape
        if not self._initialized:
            # dynamic init 
            # self._init_mu_bias(x_raw[0, 0])
            self._init_mu_bias(x_raw[0, -1])
            self._initialized = True

        x = x_raw.view(B*T, C, H, W)

        embed, skip = self.enc(x)
        _, C_, H_, W_ = embed.shape

        z = embed.view(B, T, C_, H_, W_)
        hid = self.hid(z)
        # print(hid.shape)
        hid = hid.reshape(B*T, C_, H_, W_)

        Y = self.dec(hid, skip)
        Y = Y.reshape(B, T, C, H, W)

        y_flat = Y.reshape(B*T, -1, H, W)

        y_pool = self.pool(y_flat)

        tmp = y_pool.reshape(B, T, -1) # print(tmp.shape) # [2, 4, 128]    
        # tmp = y_flat.reshape(B, T, -1) # print(tmp.shape) # [2, 4, 128]        
        # print('tmp', tmp.shape)
        coords = torch.tanh(self.mu(tmp)).view(B, T, self.num_points, 2)
        scale  = torch.sigmoid(self.scale(tmp)).view(B, T, self.num_points, 2)
        rot    = (torch.pi/2) * torch.tanh(self.rot(tmp)).view(B, T, self.num_points)
        alpha  = torch.sigmoid(self.alpha(tmp)).view(B, T, self.num_points, C)

        return coords, scale, rot, alpha, Y




def sampling_generator(N, reverse=False):
    samplings = [False, True] * (N // 2)
    if reverse: return list(reversed(samplings[:N]))
    else: return samplings[:N]


class Encoder(nn.Module):
    """3D Encoder for SimVP"""

    def __init__(self, C_in, C_hid, N_S, spatio_kernel, act_inplace=True):
        samplings = sampling_generator(N_S)
        super(Encoder, self).__init__()
        self.enc = nn.Sequential(
              ConvSC(C_in, C_hid, spatio_kernel, downsampling=samplings[0],
                     act_inplace=act_inplace),
            *[ConvSC(C_hid, C_hid, spatio_kernel, downsampling=s,
                     act_inplace=act_inplace) for s in samplings[1:]]
        )

    def forward(self, x):  # B*4, 3, 128, 128
        enc1 = self.enc[0](x)
        latent = enc1
        for i in range(1, len(self.enc)):
            latent = self.enc[i](latent)
        return latent, enc1


class Decoder(nn.Module):
    """3D Decoder for SimVP"""

    def __init__(self, C_hid, C_out, N_S, spatio_kernel, act_inplace=True):
        samplings = sampling_generator(N_S, reverse=True)
        super(Decoder, self).__init__()
        self.dec = nn.Sequential(
            *[ConvSC(C_hid, C_hid, spatio_kernel, upsampling=s,
                     act_inplace=act_inplace) for s in samplings[:-1]],
              ConvSC(C_hid, C_hid, spatio_kernel, upsampling=samplings[-1],
                     act_inplace=act_inplace)
        )
        self.readout = nn.Conv2d(C_hid, C_out, 1)

    def forward(self, hid, enc1=None):
        for i in range(0, len(self.dec)-1):
            hid = self.dec[i](hid)
        Y = self.dec[-1](hid + enc1)
        Y = self.readout(Y)
        return Y


class MidIncepNet(nn.Module):
    """The hidden Translator of IncepNet for SimVPv1"""

    def __init__(self, channel_in, channel_hid, N2, incep_ker=[3,5,7,11], groups=8, **kwargs):
        super(MidIncepNet, self).__init__()
        assert N2 >= 2 and len(incep_ker) > 1
        self.N2 = N2
        enc_layers = [gInception_ST(
            channel_in, channel_hid//2, channel_hid, incep_ker= incep_ker, groups=groups)]
        for i in range(1,N2-1):
            enc_layers.append(
                gInception_ST(channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups))
        enc_layers.append(
                gInception_ST(channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups))
        dec_layers = [
                gInception_ST(channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups)]
        for i in range(1,N2-1):
            dec_layers.append(
                gInception_ST(2*channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups))
        dec_layers.append(
                gInception_ST(2*channel_hid, channel_hid//2, channel_in,
                              incep_ker=incep_ker, groups=groups))

        self.enc = nn.Sequential(*enc_layers)
        self.dec = nn.Sequential(*dec_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T*C, H, W)

        # encoder
        skips = []
        z = x
        for i in range(self.N2):
            z = self.enc[i](z)
            if i < self.N2-1:
                skips.append(z)
        # decoder
        z = self.dec[0](z)
        for i in range(1,self.N2):
            z = self.dec[i](torch.cat([z, skips[-i]], dim=1) )

        y = z.reshape(B, T, C, H, W)
        return y


class MetaBlock(nn.Module):
    """The hidden Translator of MetaFormer for SimVP"""

    def __init__(self, in_channels, out_channels, input_resolution=None, model_type=None,
                 mlp_ratio=8., drop=0.0, drop_path=0.0, layer_i=0):
        super(MetaBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        model_type = model_type.lower() if model_type is not None else 'gsta'

        if model_type == 'gsta':
            self.block = GASubBlock(
                in_channels, kernel_size=21, mlp_ratio=mlp_ratio,
                drop=drop, drop_path=drop_path, act_layer=nn.GELU)
        elif model_type == 'convmixer':
            self.block = ConvMixerSubBlock(in_channels, kernel_size=11, activation=nn.GELU)
        elif model_type == 'convnext':
            self.block = ConvNeXtSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'hornet':
            self.block = HorNetSubBlock(in_channels, mlp_ratio=mlp_ratio, drop_path=drop_path)
        elif model_type in ['mlp', 'mlpmixer']:
            self.block = MLPMixerSubBlock(
                in_channels, input_resolution, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type in ['moga', 'moganet']:
            self.block = MogaSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop_rate=drop, drop_path_rate=drop_path)
        elif model_type == 'poolformer':
            self.block = PoolFormerSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'swin':
            self.block = SwinSubBlock(
                in_channels, input_resolution, layer_i=layer_i, mlp_ratio=mlp_ratio,
                drop=drop, drop_path=drop_path)
        elif model_type == 'uniformer':
            block_type = 'MHSA' if in_channels == out_channels and layer_i > 0 else 'Conv'
            self.block = UniformerSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop,
                drop_path=drop_path, block_type=block_type)
        elif model_type == 'van':
            self.block = VANSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path, act_layer=nn.GELU)
        elif model_type == 'vit':
            self.block = ViTSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'tau':
            self.block = TAUSubBlock(
                in_channels, kernel_size=21, mlp_ratio=mlp_ratio,
                drop=drop, drop_path=drop_path, act_layer=nn.GELU)
        else:
            assert False and "Invalid model_type in SimVP"

        if in_channels != out_channels:
            self.reduction = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        z = self.block(x)
        return z if self.in_channels == self.out_channels else self.reduction(z)


class MidMetaNet(nn.Module):
    """The hidden Translator of MetaFormer for SimVP"""

    def __init__(self, channel_in, channel_hid, N2,
                 input_resolution=None, model_type=None,
                 mlp_ratio=4., drop=0.0, drop_path=0.0):
        super(MidMetaNet, self).__init__()
        assert N2 >= 2 and mlp_ratio > 1
        self.N2 = N2
        dpr = [  # stochastic depth decay rule
            x.item() for x in torch.linspace(1e-2, drop_path, self.N2)]

        # downsample
        enc_layers = [MetaBlock(
            channel_in, channel_hid, input_resolution, model_type,
            mlp_ratio, drop, drop_path=dpr[0], layer_i=0)]
        # middle layers
        for i in range(1, N2-1):
            enc_layers.append(MetaBlock(
                channel_hid, channel_hid, input_resolution, model_type,
                mlp_ratio, drop, drop_path=dpr[i], layer_i=i))
        # upsample
        enc_layers.append(MetaBlock(
            channel_hid, channel_in, input_resolution, model_type,
            mlp_ratio, drop, drop_path=drop_path, layer_i=N2-1))
        self.enc = nn.Sequential(*enc_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T*C, H, W)

        z = x
        for i in range(self.N2):
            z = self.enc[i](z)

        y = z.reshape(B, T, C, H, W)
        return y


def test_get_optim_scheduler():
    # 1) 构造 args
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt',                default='adamw')
    parser.add_argument('--lr',     type=float, default=1e-3)
    parser.add_argument('--lr_refine', type=float, default=1e-2)
    parser.add_argument('--sched',              default='onecycle')
    parser.add_argument('--weight_decay', type=float, default=0.01)
    # parser.add_argument('--filter_bias_and_bn', action='store_true')
    parser.add_argument('--filter_bias_and_bn', type=bool, default=False,
                        help='Whether to set the weight decay of bias and bn to 0')
    parser.add_argument('--momentum',    type=float, default=0.9)
    parser.add_argument('--min_lr',      type=float, default=1e-5)
    parser.add_argument('--warmup_lr',   type=float, default=1e-6)
    parser.add_argument('--warmup_epoch',type=int,   default=1)
    parser.add_argument('--final_div_factor', type=float, default=1e4)
    args = parser.parse_args([])

    model_config = {
        'pre_seq': 4, 
        'num_channels': 1, 
        'height': 32, 
        'width': 64,
        # 
        'hid_S': 32, 
        'hid_T': 256, 
        'N_S': 2, 
        'N_T': 8, 
        'model_type': 'tau',
        # 'model_type': 'incepu',
        'mlp_ratio': 8.0, 
        'drop': 0.0, 
        'drop_path': 0.1,
        'spatio_kernel_enc': 3, 
        'spatio_kernel_dec': 3,
        'refine_num_points': 256, 
        'kernel_size': 15,
        'downsample_rate': 2
    }

    # 2) 创建模型、调用 scheduler
    model = PredGS_Model(model_config)
    optimizer, scheduler, by_epoch = get_optim_scheduler(
        args, epoch=5, model=model, steps_per_epoch=20
    )
    
    # 假设 optimizer, scheduler, by_epoch 已经由 get_optim_scheduler 返回
    print("=== OneCycleLR attributes ===")
    for name in dir(scheduler):
        # 过滤掉系统内置属性，你也可以删掉 if 条件看全量
        if not name.startswith('_'):
            print(name)
            
    print("\n=== OneCycleLR __dict__ 内容 ===")
    print(scheduler.__dict__)



    # 3) 验证 param_groups 数量和 lr
    assert len(optimizer.param_groups) == 2, \
        f"Expected 2 param groups, got {len(optimizer.param_groups)}"
    
    lrs = [pg['lr'] for pg in optimizer.param_groups]
    print("Param group learning rates:", lrs)

    # 4) 从 scheduler.optimizer.param_groups 里拿 max_lr 列表，并验证
    max_lrs = [group['max_lr'] for group in scheduler.optimizer.param_groups]
    expected = [args.lr, args.lr_refine]
    assert max_lrs == expected, \
        f"Expected max_lr per group {expected}, got {max_lrs}"

    # 5) 验证 get_last_lr() 也返回了两条 lr
    last_lrs = scheduler.get_last_lr()
    assert isinstance(last_lrs, list) and len(last_lrs) == 2, \
        f"get_last_lr() should return 2 values, got {last_lrs}"

    # 6) 确保 onecycle 返回的 by_epoch 是 False
    assert by_epoch is False, "for onecycle scheduler, by_epoch should be False"

    print("✅ test_get_optim_scheduler 通过！")

if __name__ == "__main__":
    test_get_optim_scheduler()


# def get_optim_scheduler(args, epoch, model, steps_per_epoch):
#     opt_lower = args.opt.lower()
#     weight_decay = args.weight_decay

#     # — 1. 参数分组：主干 vs refine(GS) —
#     if getattr(args, 'lr_refine', None) is not None:
#         backbone_params = []
#         refine_params   = []
#         for name, p in model.named_parameters():
#             if not p.requires_grad:
#                 continue
#             if any(name.startswith(k) for k in ('mu', 'scale', 'rot', 'alpha')):
#                 refine_params.append(p)
#             else:
#                 backbone_params.append(p)

#         # 两组 param_group，各自带 lr 和 weight_decay
#         parameters = [
#             { 'params': backbone_params,
#               'lr':     args.lr,
#               'weight_decay': weight_decay },
#             { 'params': refine_params,
#               'lr':     args.lr_refine,
#               'weight_decay': weight_decay },
#         ]
#     else:
#         # 不分 refine 时，回退到原来的 filter_bias_and_bn 逻辑
#         if args.filter_bias_and_bn:
#             skip = model.no_weight_decay() if hasattr(model, 'no_weight_decay') else {}
#             parameters = get_parameter_groups(model, weight_decay, skip)
#             # 全局 weight_decay 置 0，让每个 group 自己的 weight_decay 生效
#             weight_decay = 0.0
#         else:
#             # 单一 group，用全局 lr + weight_decay
#             parameters = [
#                 { 'params': model.parameters(),
#                   'lr':     args.lr,
#                   'weight_decay': weight_decay }
#                 ]

#     # — 2. 构造 optimizer 超参 —
#     opt_args = optim_parameters.get(opt_lower, {}).copy()
#     # 如果用了 lr_refine，param_group 已经带了 lr 和 weight_decay，就不要在 opt_args 里加
#     if getattr(args, 'lr_refine', None) is None:
#         opt_args.update(lr=args.lr, weight_decay=weight_decay)
#     if getattr(args, 'opt_eps', None)   is not None:
#         opt_args['eps']   = args.opt_eps
#     if getattr(args, 'opt_betas', None) is not None:
#         opt_args['betas'] = args.opt_betas

#     # — 3. 选择优化器 —
#     opt_root = opt_lower.split('_')[-1]
#     if opt_root in ('sgd', 'nesterov'):
#         opt_args.pop('eps', None)
#         optimizer = optim.SGD(parameters, momentum=args.momentum, nesterov=True, **opt_args)
#     elif opt_root == 'momentum':
#         opt_args.pop('eps', None)
#         optimizer = optim.SGD(parameters, momentum=args.momentum, nesterov=False, **opt_args)
#     elif opt_root == 'adam':
#         optimizer = optim.Adam(parameters, **opt_args)
#     elif opt_root == 'adamw':
#         optimizer = optim.AdamW(parameters, **opt_args)
#     elif opt_root == 'nadam':
#         optimizer = Nadam(parameters, **opt_args)
#     elif opt_root == 'radam':
#         optimizer = RAdam(parameters, **opt_args)
#     elif opt_root == 'adamp':
#         optimizer = AdamP(parameters, wd_ratio=0.01, nesterov=True, **opt_args)
#     elif opt_root == 'sgdp':
#         optimizer = SGDP(parameters, momentum=args.momentum, nesterov=True, **opt_args)
#     elif opt_root == 'adadelta':
#         optimizer = optim.Adadelta(parameters, **opt_args)
#     elif opt_root == 'adafactor':
#         if not args.lr:
#             opt_args['lr'] = None
#         optimizer = Adafactor(parameters, **opt_args)
#     elif opt_root == 'adahessian':
#         optimizer = Adahessian(parameters, **opt_args)
#     elif opt_root == 'rmsprop':
#         optimizer = optim.RMSprop(parameters, alpha=0.9, momentum=args.momentum, **opt_args)
#     elif opt_root == 'rmsproptf':
#         optimizer = RMSpropTF(parameters, alpha=0.9, momentum=args.momentum, **opt_args)
#     elif opt_root == 'nvnovograd':
#         optimizer = NvNovoGrad(parameters, **opt_args)
#     else:
#         raise ValueError(f"Invalid optimizer: {args.opt}")

#     # lookahead
#     if len(opt_lower.split('_')) > 1 and opt_lower.split('_')[0] == 'lookahead':
#         optimizer = Lookahead(optimizer)

#     # 验证：应该有两个 param_group
#     assert len(optimizer.param_groups) == 2, f"Expected 2 groups, got {len(optimizer.param_groups)}"

#     # — 4. 构造 scheduler —
#     sched_lower = args.sched.lower()
#     total_steps = epoch * steps_per_epoch
#     by_epoch = True

#     if sched_lower == 'onecycle':
#         # 如果有 lr_refine，传入两个峰值；否则单值
#         max_lr = [args.lr, args.lr_refine] if getattr(args, 'lr_refine', None) is not None else args.lr
#         lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
#             optimizer,
#             max_lr=max_lr,
#             total_steps=total_steps,
#             final_div_factor=getattr(args, 'final_div_factor', 1e4)
#         )
#         by_epoch = False

#     elif sched_lower == 'cosine':
#         lr_scheduler = CosineLRScheduler(
#             optimizer,
#             t_initial=epoch,
#             lr_min=args.min_lr,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch,
#             t_in_epochs=True,
#             k_decay=getattr(args, 'lr_k_decay', 1.0)
#         )

#     elif sched_lower == 'tanh':
#         lr_scheduler = TanhLRScheduler(
#             optimizer,
#             t_initial=epoch,
#             lr_min=args.min_lr,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch,
#             t_in_epochs=True
#         )

#     elif sched_lower == 'step':
#         lr_scheduler = StepLRScheduler(
#             optimizer,
#             decay_t=args.decay_epoch,
#             decay_rate=args.decay_rate,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch
#         )

#     elif sched_lower == 'multistep':
#         lr_scheduler = MultiStepLRScheduler(
#             optimizer,
#             decay_t=args.decay_epoch,
#             decay_rate=args.decay_rate,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch
#         )

#     else:
#         raise ValueError(f"Invalid scheduler: {args.sched}")

#     return optimizer, lr_scheduler, by_epoch


# def get_optim_scheduler(args, epoch, model, steps_per_epoch):
#     opt_lower = args.opt.lower()
#     weight_decay = args.weight_decay

#     # 如果指定了 lr_refine，就对主干和 GS 部分分别分组
#     if getattr(args, 'lr_refine', None) is not None:
#         backbone_params = []
#         gs_params = []
#         for name, p in model.named_parameters():
#             if not p.requires_grad:
#                 continue
#             # mu/scale/rot/alpha 开头的参数归为 GS 部分
#             if any(name.startswith(k) for k in ('mu', 'scale', 'rot', 'alpha')):
#                 gs_params.append(p)
#             else:
#                 backbone_params.append(p)
#         parameters = [
#             {
#                 'params': backbone_params,
#                 'lr': args.lr,
#                 'weight_decay': weight_decay
#             },
#             {
#                 'params': gs_params,
#                 'lr': args.lr_refine,
#                 'weight_decay': weight_decay
#             },
#         ]
#     else:
#         # 原来的 filter_bias_and_bn 或者直接全部参数逻辑
#         if args.filter_bias_and_bn:
#             skip = model.no_weight_decay() if hasattr(model, 'no_weight_decay') else {}
#             parameters = get_parameter_groups(model, weight_decay, skip)
#             weight_decay = 0.0
#         else:
#             parameters = model.parameters()

#     # 构造 optimizer 参数
#     opt_args = optim_parameters.get(opt_lower, {}).copy()
#     opt_args.update(lr=args.lr, weight_decay=weight_decay)
#     if getattr(args, 'opt_eps', None) is not None:
#         opt_args['eps'] = args.opt_eps
#     if getattr(args, 'opt_betas', None) is not None:
#         opt_args['betas'] = args.opt_betas

#     opt_split = opt_lower.split('_')
#     opt_lower = opt_split[-1]

#     # 选择优化器
#     if opt_lower == 'sgd' or opt_lower == 'nesterov':
#         opt_args.pop('eps', None)
#         optimizer = optim.SGD(parameters, momentum=args.momentum, nesterov=True, **opt_args)
#     elif opt_lower == 'momentum':
#         opt_args.pop('eps', None)
#         optimizer = optim.SGD(parameters, momentum=args.momentum, nesterov=False, **opt_args)
#     elif opt_lower == 'adam':
#         optimizer = optim.Adam(parameters, **opt_args)
#     elif opt_lower == 'adamw':
#         # optimizer = optim.AdamW(parameters, **opt_args)
#         optimizer = torch.optim.AdamW([
#             {'params': backbone_params, 'lr': args.lr},
#             {'params': gs_params,   'lr': args.lr_refine},
#         ], **opt_args)
#     elif opt_lower == 'nadam':
#         optimizer = Nadam(parameters, **opt_args)
#     elif opt_lower == 'radam':
#         optimizer = RAdam(parameters, **opt_args)
#     elif opt_lower == 'adamp':
#         optimizer = AdamP(parameters, wd_ratio=0.01, nesterov=True, **opt_args)
#     elif opt_lower == 'sgdp':
#         optimizer = SGDP(parameters, momentum=args.momentum, nesterov=True, **opt_args)
#     elif opt_lower == 'adadelta':
#         optimizer = optim.Adadelta(parameters, **opt_args)
#     elif opt_lower == 'adafactor':
#         if not args.lr:
#             opt_args['lr'] = None
#         optimizer = Adafactor(parameters, **opt_args)
#     elif opt_lower == 'adahessian':
#         optimizer = Adahessian(parameters, **opt_args)
#     elif opt_lower == 'rmsprop':
#         optimizer = optim.RMSprop(parameters, alpha=0.9, momentum=args.momentum, **opt_args)
#     elif opt_lower == 'rmsproptf':
#         optimizer = RMSpropTF(parameters, alpha=0.9, momentum=args.momentum, **opt_args)
#     elif opt_lower == 'nvnovograd':
#         optimizer = NvNovoGrad(parameters, **opt_args)
#     else:
#         assert False and "Invalid optimizer"

#     # 如果使用 lookahead
#     if len(opt_split) > 1 and opt_split[0] == 'lookahead':
#         optimizer = Lookahead(optimizer)

#     # 构造 scheduler
#     sched_lower = args.sched.lower()
#     total_steps = epoch * steps_per_epoch
#     by_epoch = True

#     if sched_lower == 'onecycle':
#         max_lr = [args.lr, args.lr_refine] if getattr(args, 'lr_refine', None) is not None else args.lr
#         lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
#             optimizer,
#             max_lr=max_lr,
#             total_steps=total_steps,
#             final_div_factor=getattr(args, 'final_div_factor', 1e4)
#         )
#         by_epoch = False

#     elif sched_lower == 'cosine':
#         lr_scheduler = CosineLRScheduler(
#             optimizer,
#             t_initial=epoch,
#             lr_min=args.min_lr,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch,
#             t_in_epochs=True,
#             k_decay=getattr(args, 'lr_k_decay', 1.0)
#         )

#     elif sched_lower == 'tanh':
#         lr_scheduler = TanhLRScheduler(
#             optimizer,
#             t_initial=epoch,
#             lr_min=args.min_lr,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch,
#             t_in_epochs=True
#         )

#     elif sched_lower == 'step':
#         lr_scheduler = StepLRScheduler(
#             optimizer,
#             decay_t=args.decay_epoch,
#             decay_rate=args.decay_rate,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch
#         )

#     elif sched_lower == 'multistep':
#         lr_scheduler = MultiStepLRScheduler(
#             optimizer,
#             decay_t=args.decay_epoch,
#             decay_rate=args.decay_rate,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch
#         )

#     else:
#         raise ValueError(f"Invalid scheduler: {args.sched}")

#     return optimizer, lr_scheduler, by_epoch


# def get_optim_scheduler(args, epoch, model, steps_per_epoch):
#     opt_lower = args.opt.lower()
#     weight_decay = args.weight_decay

#     # if weight_decay and filter_bias_and_bn:
#     if args.filter_bias_and_bn:
#         if hasattr(model, 'no_weight_decay'):
#             skip = model.no_weight_decay()
#         else:
#             skip = {}
#         parameters = get_parameter_groups(model, weight_decay, skip)
#         weight_decay = 0.
#     else:
#         parameters = model.parameters()

#     opt_args = optim_parameters.get(opt_lower, dict())
#     opt_args.update(lr=args.lr, weight_decay=weight_decay)
#     if hasattr(args, 'opt_eps') and args.opt_eps is not None:
#         opt_args['eps'] = args.opt_eps
#     if hasattr(args, 'opt_betas') and args.opt_betas is not None:
#         opt_args['betas'] = args.opt_betas

#     opt_split = opt_lower.split('_')
#     opt_lower = opt_split[-1]
#     if opt_lower == 'sgd' or opt_lower == 'nesterov':
#         opt_args.pop('eps', None)
#         optimizer = optim.SGD(parameters, momentum=args.momentum, nesterov=True, **opt_args)
#     elif opt_lower == 'momentum':
#         opt_args.pop('eps', None)
#         optimizer = optim.SGD(parameters, momentum=args.momentum, nesterov=False, **opt_args)
#     elif opt_lower == 'adam':
#         optimizer = optim.Adam(parameters, **opt_args)
#     elif opt_lower == 'adamw':
#         optimizer = optim.AdamW(parameters, **opt_args)
#     elif opt_lower == 'nadam':
#         optimizer = Nadam(parameters, **opt_args)
#     elif opt_lower == 'radam':
#         optimizer = RAdam(parameters, **opt_args)
#     elif opt_lower == 'adamp':
#         optimizer = AdamP(parameters, wd_ratio=0.01, nesterov=True, **opt_args)
#     elif opt_lower == 'sgdp':
#         optimizer = SGDP(parameters, momentum=args.momentum, nesterov=True, **opt_args)
#     elif opt_lower == 'adadelta':
#         optimizer = optim.Adadelta(parameters, **opt_args)
#     elif opt_lower == 'adafactor':
#         if not args.lr:
#             opt_args['lr'] = None
#         optimizer = Adafactor(parameters, **opt_args)
#     elif opt_lower == 'adahessian':
#         optimizer = Adahessian(parameters, **opt_args)
#     elif opt_lower == 'rmsprop':
#         optimizer = optim.RMSprop(parameters, alpha=0.9, momentum=args.momentum, **opt_args)
#     elif opt_lower == 'rmsproptf':
#         optimizer = RMSpropTF(parameters, alpha=0.9, momentum=args.momentum, **opt_args)
#     elif opt_lower == 'nvnovograd':
#         optimizer = NvNovoGrad(parameters, **opt_args)
#     else:
#         assert False and "Invalid optimizer"

#     if len(opt_split) > 1:
#         if opt_split[0] == 'lookahead':
#             optimizer = Lookahead(optimizer)

#     sched_lower = args.sched.lower()
#     total_steps = epoch * steps_per_epoch
#     by_epoch = True
#     if sched_lower == 'onecycle':
#         lr_scheduler = optim.lr_scheduler.OneCycleLR(
#             optimizer,
#             max_lr=args.lr,
#             total_steps=total_steps,
#             final_div_factor=getattr(args, 'final_div_factor', 1e4))
#         by_epoch = False
#     elif sched_lower == 'cosine':
#         lr_scheduler = CosineLRScheduler(
#             optimizer,
#             t_initial=epoch,
#             lr_min=args.min_lr,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch,
#             t_in_epochs=True,  # update lr by_epoch
#             k_decay=getattr(args, 'lr_k_decay', 1.0))
#     elif sched_lower == 'tanh':
#         lr_scheduler = TanhLRScheduler(
#             optimizer,
#             t_initial=epoch,
#             lr_min=args.min_lr,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch,
#             t_in_epochs=True)  # update lr by_epoch
#     elif sched_lower == 'step':
#         lr_scheduler = StepLRScheduler(
#             optimizer,
#             decay_t=args.decay_epoch,
#             decay_rate=args.decay_rate,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch)
#     elif sched_lower == 'multistep':
#         lr_scheduler = MultiStepLRScheduler(
#             optimizer,
#             decay_t=args.decay_epoch,
#             decay_rate=args.decay_rate,
#             warmup_lr_init=args.warmup_lr,
#             warmup_t=args.warmup_epoch)
#     else:
#         assert False and "Invalid scheduler"

#     return optimizer, lr_scheduler, by_epoch
