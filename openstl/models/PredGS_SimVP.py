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


class _AttnFuse(nn.Module):
    """Per-pixel sigmoid-gated fusion of Y and rendered branches.

    Input  cat: [B*T, 2C, H, W] = concat([Y, render], dim=1)
    Output      [B*T, C,  H, W]

    Equivalent to: g = sigmoid(MLP(cat)); out = g * Y + (1-g) * render
    where g is a per-pixel, per-channel learned gate in [0,1]. Used as
    the attention-fusion ablation alongside the existing
    paper Tab. 8 rows (TAU only, GS only, add, concat).
    """
    def __init__(self, C: int, hid: int):
        super().__init__()
        self.C = C
        self.gate = nn.Sequential(
            nn.Conv2d(2*C, hid, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid, C, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, cat):
        g = self.gate(cat)
        Y_part = cat[:, :self.C]
        R_part = cat[:, self.C:]
        return g * Y_part + (1 - g) * R_part


class _CrossAttnFuse(nn.Module):
    """Transformer-style cross-attention fusion: Q from Y, K/V from render.

    Spatial positions are treated as tokens. To keep the attention matrix
    cheap on TaxiBJ (H=W=32 -> 1024 tokens otherwise), Q/K/V are spatially
    pooled to (attn_size, attn_size) before scaled dot-product attention,
    and the output is bilinear-upsampled back to (H, W) before a residual
    add to Y. This is the second attention-fusion variant (alongside the sigmoid-
    gated learnable-gate row produced by `_AttnFuse`).
    """
    def __init__(self, C: int, hid: int = 16, num_heads: int = 4, attn_size: int = 8):
        super().__init__()
        assert hid % num_heads == 0, f"hid={hid} must be divisible by num_heads={num_heads}"
        self.C = C
        self.hid = hid
        self.num_heads = num_heads
        self.head_dim = hid // num_heads
        self.attn_size = attn_size
        self.q_proj = nn.Conv2d(C, hid, kernel_size=1)
        self.k_proj = nn.Conv2d(C, hid, kernel_size=1)
        self.v_proj = nn.Conv2d(C, hid, kernel_size=1)
        self.out_proj = nn.Conv2d(hid, C, kernel_size=1)

    def forward(self, cat):
        BT, _, H, W = cat.shape
        Y = cat[:, :self.C]
        R = cat[:, self.C:]
        Q = F.adaptive_avg_pool2d(self.q_proj(Y), self.attn_size)
        K = F.adaptive_avg_pool2d(self.k_proj(R), self.attn_size)
        V = F.adaptive_avg_pool2d(self.v_proj(R), self.attn_size)
        S = self.attn_size
        # [BT, hid, S, S] -> [BT, num_heads, S*S, head_dim]
        def to_tokens(x):
            return x.reshape(BT, self.num_heads, self.head_dim, S * S).transpose(-1, -2).contiguous()
        q, k, v = to_tokens(Q), to_tokens(K), to_tokens(V)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(BT, self.hid, S, S)
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        out = self.out_proj(out)
        return Y + out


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

        # Fusion module. Backward-compatible: existing configs without
        # `fusion_type` get the default concat+1x1 conv (unchanged from
        # paper). Set `'fusion_type': 'attention'` in the model_config to
        # use a gated-attention fusion (attention-fusion ablation).
        self.fusion_type = model_config.get('fusion_type', 'concat')
        C = model_config['num_channels']
        if self.fusion_type == 'concat':
            self.fuse = nn.Sequential(nn.Conv2d(2*C, C, kernel_size=1))
        elif self.fusion_type == 'attention':
            # Per-pixel, per-channel sigmoid gate that blends Y and render.
            #   g = sigmoid(MLP_1x1(concat([Y, render])))  in [0,1]
            #   y_final = g * Y + (1 - g) * render
            # Hidden dim max(8, 2C) keeps the gate non-trivial even for C=1.
            hid = max(8, 2*C)
            self.fuse = _AttnFuse(C, hid)
        elif self.fusion_type == 'cross_attention':
            # Transformer-style cross-attention: Q from Y, K/V from render,
            # 4 heads, hid_dim=16, attention computed on a 8x8 spatial pool
            # (then bilinear-upsampled back) for cost reasons. Residual to Y.
            # See _CrossAttnFuse above.
            self.fuse = _CrossAttnFuse(C, hid=16, num_heads=4, attn_size=8)
        else:
            raise ValueError(f"unknown fusion_type: {self.fusion_type!r}")

    # def forward(self, video_seq):
    #     """
    #     Args:
    #         video_seq: Tensor[B, T, C, H, W]
    #     Returns: (x_recon, x_recon, x_recon)  三个相同张量以兼容老接口
    #     """
    #     # 1) SimVP_Model 输出
    #     coords, scale, rot, alpha, Y = self.encoder(video_seq)

    #     color_y = fetch_color_from_image(Y , coords)
    #     alpha_with_color = color_y * alpha
    #     x_recon = self.renderer(coords, scale, rot, alpha_with_color)

    #     B, T, C, H, W = Y.shape
    #     cat = torch.cat([Y, x_recon], dim=2)   # [B,T,2C,H,W]
    #     cat = cat.reshape(B*T, 2*C, H, W)      # [B*T,2C,H,W]
    #     fused = self.fuse(cat)                 # [B*T,  C,H,W]
    #     y_fuse = fused.reshape(B, T, C, H, W)  # [B,T,C,H,W]
    #     return y_fuse, Y, x_recon

    def forward(self, video_seq):
        """
        Args:
            video_seq: Tensor[B, T, C, H, W]
        Returns: (x_recon, x_recon, x_recon)  三个相同张量以兼容老接口
        """
        # 1) SimVP_Model 输出
        coords, scale, rot, alpha, Y = self.encoder(video_seq)

        x_recon = self.renderer(coords, scale, rot, alpha)
        B, T, C, H, W = Y.shape
        cat = torch.cat([Y, x_recon], dim=2)   # [B,T,2C,H,W]
        cat = cat.reshape(B*T, 2*C, H, W)      # [B*T,2C,H,W]
        fused = self.fuse(cat)                 # [B*T,  C,H,W]
        y_fuse = fused.reshape(B, T, C, H, W)  # [B,T,C,H,W]
        return y_fuse, Y, x_recon


# class PredGS_Model(nn.Module):
#     def __init__(self, model_config, **kwargs):
#         super().__init__()
#         in_shape = (
#             model_config['pre_seq'],
#             model_config['num_channels'],
#             model_config['height'],
#             model_config['width'],
#         )
#         self.encoder = SimVP_Model(
#             in_shape,
#             hid_S=model_config['hid_S'],
#             hid_T=model_config['hid_T'],
#             N_S=model_config['N_S'],
#             N_T=model_config['N_T'],
#             model_type=model_config['model_type'],
#             mlp_ratio=model_config['mlp_ratio'],
#             drop=model_config['drop'],
#             drop_path=model_config['drop_path'],
#             spatio_kernel_enc=model_config['spatio_kernel_enc'],
#             spatio_kernel_dec=model_config['spatio_kernel_dec'],
#             num_points=model_config['refine_num_points'],
#             downsample_rate=model_config['downsample_rate']
#         )

#         self.renderer = VectorizedGaussianRendererCuda(
#             image_size=(model_config['height'], model_config['width']),
#             kernel_size=model_config['kernel_size']
#         )
#     def forward(self, video_seq):
#         """
#         Args:
#             video_seq: Tensor[B, T, C, H, W]
#         Returns: (x_recon, x_recon, x_recon)  三个相同张量以兼容老接口
#         """
#         # 1) SimVP_Model 输出
#         coords, scale, rot, alpha, Y = self.encoder(video_seq)
#         # feat_map here is the Y output from SimVP, shape [B,T,C,H,W]

#         # color_y = fetch_color_from_image(Y , coords)

#         # alpha_with_color = color_y * alpha

#         x_recon = self.renderer(coords, scale, rot, alpha)
#         # x_recon = self.renderer(coords, scale, rot, alpha_with_color)

#         # y_pred = x_recon + Y
#         # 为了和老版 PredGS_Model 接口一致，返回三份相同内容
#         # return y_pred, Y, x_recon
#         return x_recon, Y, x_recon

#     def forward(self, video_seq):
#         """
#         Args:
#             video_seq: Tensor[B, T, C, H, W]
#         Returns: (x_recon, x_recon, x_recon)  三个相同张量以兼容老接口
#         """
        
#         # 1) SimVP_Model 输出
#         coords, scale, rot, alpha, Y = self.encoder(video_seq)
# 	    # alpha: (B, T, P, C)

# 	    # 4) 渲染
#         x_recon = self.renderer(coords, scale, rot, alpha)
#         # x_pred = x_recon + Y
#         return x_recon, Y, x_recon  
        # return x_pred, Y, x_recon  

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

        self.num_points = num_points
        self.mu    = nn.Linear(flat_dim, self.num_points*2)
        self.scale = nn.Linear(flat_dim, self.num_points*2)
        self.rot   = nn.Linear(flat_dim, self.num_points)
        self.alpha = nn.Linear(flat_dim, self.num_points * C)
        # self.alpha = nn.Linear(flat_dim, self.num_points * 1)

        # self.color = nn.Linear(flat_dim, self.num_points * C)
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

# 假设你的 model_config 如下：
# model_config = {
#     'pre_seq': 4, 
#     'num_channels': 2, 
#     #
#     'height': 32, 
#     'width': 32,
#     'hid_S': 32, 
#     'hid_T': 256, 
#     'N_S': 2, 
#     'N_T': 8, 
#     'model_type': 'tau',
#     # 'model_type': 'incepu',
#     'mlp_ratio': 8.0, 
#     'drop': 0.0, 
#     'drop_path': 0.1,
#     'spatio_kernel_enc': 3, 
#     'spatio_kernel_dec': 3,
#     'refine_num_points': 256, 
#     'kernel_size': 15,
#     'downsample_rate': 4
# }

# model = PredGS_Model(model_config).cuda()
# video = torch.randn(1, 4, 2, 32, 32, device='cuda')
# y_recon, _, _ = model(video)
# print(y_recon.shape)  # [2,4,2,32,32]
# print(model)
# flops = FlopCountAnalysis(model, video)
# print(f'Number of flops: {flop_count_table(flops)}')

# model_config = {
#     'pre_seq': 4, 
#     'num_channels': 3, 
#     'height': 256, 
#     'width': 256,
#     # 
#     'hid_S': 32, 
#     'hid_T': 256, 
#     'N_S': 2, 
#     'N_T': 8, 
#     'model_type': 'tau',
#     # 'model_type': 'incepu',
#     'mlp_ratio': 8.0, 
#     'drop': 0.0, 
#     'drop_path': 0.1,
#     'spatio_kernel_enc': 3, 
#     'spatio_kernel_dec': 3,
#     'refine_num_points': 256, 
#     'kernel_size': 15,
#     'downsample_rate': 16
# }

# model = PredGS_Model(model_config).cuda()
# video = torch.randn(1, 4, 3, 256, 256, device='cuda')
# y_recon, _, _ = model(video)
# print(y_recon.shape)  # [2,4,2,32,32]
# print(model)
# flops = FlopCountAnalysis(model, video)
# print(f'Number of flops: {flop_count_table(flops)}')

if __name__ == '__main__':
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

    model = PredGS_Model(model_config).cuda()
    video = torch.randn(1, 4, 1, 32, 64, device='cuda')
    y_recon, _, _ = model(video)
    print(y_recon.shape)  # [2,4,2,32,32]
    # print(model)
    # flops = FlopCountAnalysis(model, video)
    # print(f'Number of flops: {flop_count_table(flops)}')