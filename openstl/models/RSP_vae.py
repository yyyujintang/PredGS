import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import numpy as np
import os
from openstl.utils import measure_throughput
from fvcore.nn import FlopCountAnalysis, flop_count_table
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from openstl.modules import Attention, PreNorm, FeedForward
import math

from functools import partial
import torch.distributions as td

class SwiGLU(nn.Module):
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.SiLU,
            norm_layer=None,
            bias=True,
            drop=0.,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)

        self.fc1_g = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.fc1_x = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def init_weights(self):
        nn.init.ones_(self.fc1_g.bias)
        nn.init.normal_(self.fc1_g.weight, std=1e-6)

    def forward(self, x):
        x_gate = self.fc1_g(x)
        x = self.fc1_x(x)
        x = self.act(x_gate) * x
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x

class GatedTransformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., attn_dropout=0., drop_path=0.1):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=attn_dropout)),
                PreNorm(dim, SwiGLU(dim, mlp_dim, drop=dropout)),
                DropPath(drop_path) if drop_path > 0. else nn.Identity(),
                DropPath(drop_path) if drop_path > 0. else nn.Identity()
            ]))
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)       
            
    def forward(self, x):
        for attn, ff, drop_path1,drop_path2 in self.layers:
            x = x + drop_path1(attn(x))
            x = x + drop_path2(ff(x))
        return self.norm(x)

def sinusoidal_embedding(n_channels, dim):
    pe = torch.FloatTensor([[p / (10000 ** (2 * (i // 2) / dim)) for i in range(dim)]
                            for p in range(n_channels)])
    pe[:, 0::2] = torch.sin(pe[:, 0::2])
    pe[:, 1::2] = torch.cos(pe[:, 1::2])
    return rearrange(pe, '... -> 1 ...')

class PredFormerLayer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., attn_dropout=0., drop_path=0.1):
        super(PredFormerLayer, self).__init__()
        
        self.ts_temporal_transformer = GatedTransformer(dim, depth, heads, dim_head, 
                                                   mlp_dim, dropout, attn_dropout, drop_path)
        self.ts_space_transformer = GatedTransformer(dim, depth, heads, dim_head, 
                                                mlp_dim, dropout, attn_dropout, drop_path)
        self.st_space_transformer = GatedTransformer(dim, depth, heads, dim_head, 
                                                mlp_dim, dropout, attn_dropout, drop_path)
        self.st_temporal_transformer = GatedTransformer(dim, depth, heads, dim_head, 
                                                   mlp_dim, dropout, attn_dropout, drop_path)

    def forward(self, x):
        b, t, n, _ = x.shape        
        x_ts, x_ori = x, x    
        
        
        # ts-t branch
        x_ts = rearrange(x_ts, 'b t n d -> b n t d')
        x_ts = rearrange(x_ts, 'b n t d -> (b n) t d')
        x_ts = self.ts_temporal_transformer(x_ts)
        
        # ts-s branch
        x_ts = rearrange(x_ts, '(b n) t d -> b n t d', b=b)
        x_ts = rearrange(x_ts, 'b n t d -> b t n d')
        x_ts = rearrange(x_ts, 'b t n d -> (b t) n d') 
        x_ts = self.ts_space_transformer(x_ts)


        # ts output branch     
        x_ts = rearrange(x_ts, '(b t) n d -> b t n d', b=b) 
  
        # add   
        # x_ts += x_ori
        
        x_st, x_ori = x_ts, x_ts     
        
        # st-s branch
        x_st = rearrange(x_st, 'b t n d -> (b t) n d')
        x_st = self.st_space_transformer(x_st)
        
        # st-t branch
        x_st = rearrange(x_st, '(b t) ... -> b t ...', b=b)  
        x_st = x_st.permute(0, 2, 1, 3) # b n T d        
        x_st = rearrange(x_st, 'b n t d -> (b n) t d')  
        x_st = self.st_temporal_transformer(x_st)

        # st output branch     
        x_st = rearrange(x_st, '(b n) t d -> b n t d', b=b)
        x_st = rearrange(x_st, 'b n t d -> b t n d', b=b) 
        
        return x_st

class RSP_Model(nn.Module):
    def __init__(self, model_config, **kwargs):
        super().__init__()
        self.height = model_config['height']
        self.width = model_config['width']
        self.patch_size = model_config['patch_size']
        self.in_chans = model_config['in_chans']
        self.embed_dim = model_config['embed_dim']
        self.depth = model_config['depth']
        self.T = model_config['pre_seq']
        self.num_heads = model_config['num_heads']
        self.stoch = model_config['stoch']
        self.discrete = model_config['discrete']
        self.decoder_embed_dim = model_config['decoder_embed_dim']
        self.mlp_ratio = model_config['mlp_ratio']
        self.norm_layer = nn.LayerNorm
        self.norm_pix_loss = model_config['norm_pix_loss']
        self.kl_scale = model_config['kl_scale']
        self.kl_balance = model_config['kl_balance']
        self.kl_freebit = model_config['kl_freebit']
        self.noise_scale = model_config['noise_scale']
        self.dropout = model_config['dropout']
        self.attn_dropout = model_config['attn_dropout']
        self.drop_path = model_config['drop_path']
        self.pretrained_path = model_config['pretrained_path']

        self.num_patches_h = self.height // self.patch_size
        self.num_patches_w = self.width // self.patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w
        self.patch_dim = self.in_chans * self.patch_size ** 2

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b t c (h p1) (w p2) -> b t (h w) (p1 p2 c)', p1=self.patch_size, p2=self.patch_size),
            nn.Linear(self.patch_dim, self.embed_dim),
        )

        # self.encoder_pos_embed = nn.Parameter(sinusoidal_embedding(self.num_patches, self.embed_dim),
        #     requires_grad=False).view(1, self.num_patches, self.embed_dim)
        self.encoder_pos_embed = nn.Parameter(sinusoidal_embedding(self.T * self.num_patches, self.embed_dim),
                                        requires_grad=False).view(1, self.T, self.num_patches, self.embed_dim)

        self.blocks = nn.ModuleList([
            PredFormerLayer(self.embed_dim, 1, self.num_heads, self.embed_dim//self.num_heads, self.embed_dim * self.mlp_ratio, self.dropout, self.attn_dropout, self.drop_path)
            for i in range(self.depth)
        ])

        # self.blocks = GatedTransformer(self.embed_dim, self.depth, self.num_heads, self.embed_dim//self.num_heads, 
        #                                 self.embed_dim * self.mlp_ratio, self.dropout, self.attn_dropout, self.drop_path)

        stoch_size = self.stoch * self.discrete if self.discrete != 0 else self.stoch * 2

        self.z_proj = nn.Linear(stoch_size, self.embed_dim)
        self.decoder_fuse = nn.Linear(self.embed_dim*2, self.decoder_embed_dim)

        self.to_posterior = nn.Sequential(
            nn.Linear(self.embed_dim * 2, self.embed_dim * 2),
            nn.ReLU(),
            nn.Linear(self.embed_dim * 2, stoch_size),
        )

        self.to_prior = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 2),
            nn.ReLU(),
            nn.Linear(self.embed_dim * 2, stoch_size),
        )

        self.decoder_norm = self.norm_layer(self.decoder_embed_dim)
        self.decoder_pred = nn.Linear(self.decoder_embed_dim, self.in_chans * self.patch_size ** 2)

        if self.pretrained_path is not None:
            print(f"Loading pretrained weights from: {self.pretrained_path}")
            if torch.cuda.is_available():
                device = 'cuda'
            else:
                device = 'cpu'
            self.load_pretrained_encoder(self.pretrained_path)

    def unpatchify(self, x):
        p = self.patch_size
        h, w = self.num_patches_h, self.num_patches_w
        # assert h * w == x.shape[1]
        x = x.view(x.shape[0], self.T, h, w, self.in_chans, p, p)
        x = x.permute(0, 1, 4, 2, 5, 3, 6).reshape(x.shape[0], self.T, self.in_chans, h * p, w * p)
        return x


    def perturb(self, x):
        noise = torch.randn_like(x) * self.noise_scale
        return x + noise

    def load_pretrained_encoder(self, pretrained_path):
        state_dict = torch.load(pretrained_path)
        encoder_keys = ['to_patch_embedding', 'encoder_pos_embed', 'blocks'] 
        pretrained_dict = {k: v for k, v in state_dict.items() if any(key in k for key in encoder_keys)}
        self.load_state_dict(pretrained_dict, strict=False)  # 使用 strict=False 以避免不匹配问题

    def forward_encoder(self, imgs):
        # print('1')
        x = self.to_patch_embedding(imgs)
        # print('2')
        x += self.encoder_pos_embed.to(x.device)   
        # print('3')
        for blk in self.blocks:
            x = blk(x)
        return x

    def forward_decoder_fut(self, x):
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)

        return x

    def forward_loss(self, imgs, pred):
        loss = ((imgs - pred) ** 2).mean()
        return loss


    # def make_dist(self, logits):
    #     if self.discrete != 0:
    #         # print('2', logits.shape)
    #         # logits = logits.reshape([-1, self.stoch, self.discrete])
    #         logits = logits.reshape([-1, self.num_patches, self.stoch, self.discrete])
    #         # logits = logits.reshape([-1, self.T, self.stoch, self.discrete]) RSP是[2,32,32] 我们这里是[2,128,32,32]
    #         # 差别在于这里，如果不索引的话，会对4桢的分布整体一起算
    #         # print('3', logits.shape)
    #         dist = td.Independent(td.OneHotCategoricalStraightThrough(logits=logits), 1)
    #     else:
    #         mean, std = torch.split(logits, 2, -1)
    #         dist = td.Normal(mean, std)
    #     return dist
    def make_dist(self, logits):
        if self.discrete != 0:
            # logits shape: [B, L, stoch * discrete]
            B, L, _ = logits.shape
            logits = logits.view(B, L, self.stoch, self.discrete)
            # 每个位置有 stoch 个 onehot 分布，每个维度是 discrete 类别
            dist = td.Independent(td.OneHotCategoricalStraightThrough(logits=logits), 1)  # over discrete
        else:
            # logits shape: [B, L, 2 * stoch]
            mean, log_std = torch.chunk(logits, 2, dim=-1)  # each: [B, L, stoch]
            std = torch.exp(log_std.clamp(min=-10.0, max=2.0))  # 防止梯度爆炸
            dist = td.Normal(mean, std)
        return dist

    def kl_loss(self, post_logits, prior_logits):
        # print('1', post_logits.shape)
        balance = self.kl_balance
        freebit = self.kl_freebit
        post_to_prior_kl = td.kl_divergence(
            self.make_dist(post_logits), self.make_dist(prior_logits.detach())
        )
        prior_to_post_kl = td.kl_divergence(
            self.make_dist(post_logits.detach()), self.make_dist(prior_logits)
        )
        kl_value = (
            post_to_prior_kl * balance + prior_to_post_kl * (1.0 - balance)
        ).mean()
        kl_loss = torch.maximum(kl_value, torch.ones_like(kl_value) * freebit)
        return kl_loss, kl_value

    def forward_train(self, src_imgs, tgt_imgs):
        B, T, C, H, W = src_imgs.shape

        # encoder
        src_h = self.forward_encoder(src_imgs)            # [B, T, L, D]
        tgt_h = self.forward_encoder(self.perturb(tgt_imgs))  # [B, T, L, D]

        # feature avg over time
        src_feat = src_h.mean(1)       # [B, L, D]
        tgt_feat = tgt_h.mean(1)       # [B, L, D]

        # posterior and prior
        post_h = torch.cat([src_feat, tgt_feat], dim=-1)  # [B, L, 2D]
        post_logits = self.to_posterior(post_h)
        post_z = self.make_dist(post_logits).rsample()
        # print(post_z.shape)

        prior_logits = self.to_prior(src_feat)
        kl_loss, _ = self.kl_loss(post_logits, prior_logits)

        # fuse z and src_h
        # print(post_z.shape)
        z_proj = self.z_proj(post_z.flatten(2,3))  
        # print(z_proj.shape)                                    # [B, L, D]
        z_expand = z_proj.unsqueeze(1).expand(-1, T, -1, -1)               # [B, T, L, D]
        decoder_input = torch.cat([src_h, z_expand], dim=-1)              # [B, T, L, 2D]
        # print(decoder_input.shape)
        # decode
        # x = src_h + z_expand
        x = self.decoder_fuse(decoder_input)         # [B, T, L, D']
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)                     # [B, T, L, patch_dim]
        pred_y = self.unpatchify(x)                  # [B, T, C, H, W]

        loss_post = self.forward_loss(tgt_imgs, pred_y)
        loss = loss_post + self.kl_scale * kl_loss
        return loss, pred_y
    def forward_val(self, src_imgs, tgt_imgs):
        B, T, C, H, W = src_imgs.shape

        src_h = self.forward_encoder(src_imgs)        # [B, T, L, D]
        src_feat = src_h.mean(1)                      # [B, L, D]
        prior_logits = self.to_prior(src_feat)
        prior_z = self.make_dist(prior_logits).sample()

        z_proj = self.z_proj(prior_z.flatten(2,3))                                      # [B, L, D]
        z_expand = z_proj.unsqueeze(1).expand(-1, T, -1, -1)               # [B, T, L, D]
        decoder_input = torch.cat([src_h, z_expand], dim=-1)              # [B, T, L, 2D]
        # x = src_h + z_expand
        x = self.decoder_fuse(decoder_input)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        pred_y = self.unpatchify(x)                                       # [B, T, C, H, W]

        loss = self.forward_loss(tgt_imgs, pred_y)
        return loss, pred_y

    def forward(self, src_imgs, tgt_imgs):
        if self.training:
            return self.forward_train(src_imgs, tgt_imgs)
        else:
            return self.forward_val(src_imgs, tgt_imgs)


# def test_rsp_model():
#     # 配置字典，包含所有必需的超参数
#     model_config = {
#         'height': 32,
#         'width': 64,
#         'patch_size': 4,
#         'pre_seq': 4,  
#         'in_chans': 2,  # 假设输入是RGB图像
#         'embed_dim': 256,
#         'depth': 4,
#         'num_heads': 8,
#         'stoch': 32,
#         'discrete': 32,
#         'decoder_embed_dim': 256,
#         'mlp_ratio': 4,
#         'norm_pix_loss': True,
#         'kl_scale': 0.01,
#         'kl_balance': 0.2,
#         'kl_freebit': 0.1,
#         'noise_scale': 0.5,
#         'dropout': 0.0,
#         'attn_dropout': 0.0,
#         'drop_path': 0.0,
#         'pretrained_path': None
#         # 'pretrained_path': 'work_dirs/taxibj/2025-05-06-17-41_PredFormer_S_depth4_0->4_sd0.1_dp0.1_ps8_bs16_256_8_32_1e-3_Adamw_onecycle_200ep/checkpoint.pth'
#     }
    
#     # 初始化模型
#     model = RSP_Model(model_config)
#     model.eval()
    
#     # 生成假的输入图像数据
#     batch_size = 2
#     src_imgs = torch.rand(batch_size, model_config['pre_seq'], model_config['in_chans'], model_config['height'], model_config['width'])
#     tgt_imgs = torch.rand(batch_size, model_config['pre_seq'], model_config['in_chans'], model_config['height'], model_config['width'])
    
#     # 模型前向过程
#     try:
#         loss, pred_y = model(src_imgs, tgt_imgs)
#         print(f"Loss: {loss.item()}")
#         # print(f"Prediction shape: {tgt_pred.shape}")
#         print(f"Prediction shape: {pred_y.shape}")
#         # print(f"Metrics: {metrics}")
#     except Exception as e:
#         print(f"An error occurred during model testing: {e}")

# # 执行测试函数
# test_rsp_model()
