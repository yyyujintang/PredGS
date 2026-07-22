import torch
import predgs  # 你通过 setup.py 安装生成的模块
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2



def init_points_weighted(
    img: np.ndarray,
    num_points: int,
    eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """
    加权采样并返回多通道亮度：
      - 使用所有通道强度之和作为采样概率，对均匀网格点有放回采样
      - 不进行排序，保持采样顺序
      - 返回每个采样点在 atanh 空间的坐标，以及对应的每个通道的亮度

    Args:
        img: C x H x W numpy array，值 >= 0，用于计算采样概率和亮度
        num_points: 需要采样的点数 N
        eps: 防止 atanh(±1) 的截断阈值

    Returns:
        raw_coords: (N, 2) float32 ndarray，atanh 空间坐标
        brightness: (N, C) float32 ndarray，每个点在各通道的原始亮度
    """
    C, H, W = img.shape

    # 1) 构建归一化网格 [-1,1]
    xs = np.linspace(-1, 1, W)
    ys = np.linspace(-1, 1, H)
    grid_x, grid_y = np.meshgrid(xs, ys)
    coords = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)  # [H*W, 2]

    # 2) 构造加权概率（使用所有通道强度之和）
    probs = img.sum(axis=0).ravel().astype(np.float64)
    probs = np.clip(probs, 0, None)
    if probs.sum() <= 0:
        probs = np.ones_like(probs)
    probs /= probs.sum()

    # 3) 有放回加权采样索引
    idx = np.random.choice(len(coords), size=num_points, replace=True, p=probs)
    sampled_pts = coords[idx]             # [N, 2]

    # 4) 对应像素索引并取多通道亮度
    # cols = np.round((sampled_pts[:,0] + 1) / 2 * (W - 1)).astype(int)
    # rows = np.round((sampled_pts[:,1] + 1) / 2 * (H - 1)).astype(int)
    # brightness = img[:, rows, cols].T      # [N, C]

    # 5) clamp & atanh 变换
    sampled_pts = np.clip(sampled_pts, -1 + eps, 1 - eps)
    raw_coords = np.arctanh(sampled_pts).astype(np.float32)  # [N, 2]

    # return raw_coords, brightness.astype(np.float32)
    return raw_coords
    
def init_points_grid(
    img: np.ndarray,
    num_points: int,
    eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """
    均匀网格初始化坐标，并返回每个点对应的多通道图像亮度。

    Args:
        img: C x H x W numpy array，原始多通道强度
        num_points: 需要的点数 N
        eps: clamp 边界防止 atanh(±1)

    Returns:
        raw_coords: (N,2) float32 ndarray，atanh 空间坐标
        brightness: (N,C) float32 ndarray，对应每个点的 img 通道亮度
    """
    C, H, W = img.shape

    # 1) 计算 grid_h, grid_w 保证 grid_h * grid_w >= N 且尽量接近正方形
    grid_h = int(np.sqrt(num_points))
    if grid_h * grid_h < num_points:
        grid_h += 1
    grid_w = int(np.ceil(num_points / grid_h))

    # 2) 在 [-1,1] 区间上等距生成网格
    ys = np.linspace(-1, 1, grid_h)
    xs = np.linspace(-1, 1, grid_w)
    grid_x, grid_y = np.meshgrid(xs, ys)   # shapes (grid_h, grid_w)

    # 3) 展平并截取前 N 个点
    coords = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)  # (grid_h*grid_w, 2)
    coords = coords[:num_points]  # (N,2)

    # 4) 对应像素索引并取多通道亮度
    # cols = np.round((coords[:,0] + 1) / 2 * (W - 1)).astype(int)
    # rows = np.round((coords[:,1] + 1) / 2 * (H - 1)).astype(int)
    # brightness: shape (C, N)
    # brightness_C_N = img[:, rows, cols]  # (C, N)
    # brightness = brightness_C_N.T  # (N, C)

    # 5) clamp & atanh 变换
    coords = np.clip(coords, -1 + eps, 1 - eps)
    raw_coords = np.arctanh(coords).astype(np.float32)  # (N,2)

    # return raw_coords, brightness.astype(np.float32)
    return raw_coords


def init_points_corners(
    img: np.ndarray,
    num_points: int,
    eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """
    利用 Shi–Tomasi 角点检测初始化坐标，并返回每个点对应的多通道图像亮度。

    Args:
        img: C x H x W numpy array，原始多通道强度
        num_points: 需要的点数 N
        eps: clamp 边界防止 atanh(±1)

    Returns:
        raw_coords: (N,2) float32 ndarray，atanh 空间坐标
        brightness:  (N,C) float32 ndarray，对应每个点的 img 通道亮度
    """
    C, H, W = img.shape

    # 1) 转为单通道灰度图
    #    这里直接对各通道取平均并转为 uint8
    gray = np.mean(img, axis=0).astype(np.uint8)

    # 2) 用 Shi–Tomasi 检测角点
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=num_points,
        qualityLevel=0.01,
        minDistance=5
    )
    if corners is None:
        # 落空时，直接随机选择一些像素点
        corners = np.stack([
            np.random.randint(0, W, size=num_points),
            np.random.randint(0, H, size=num_points)
        ], axis=1)
    else:
        corners = corners.reshape(-1, 2)  # (M,2)
        # 如果检测到的点少于 num_points，就补随机点
        if corners.shape[0] < num_points:
            num_pad = num_points - corners.shape[0]
            pad = np.stack([
                np.random.randint(0, W, size=num_pad),
                np.random.randint(0, H, size=num_pad)
            ], axis=1)
            corners = np.vstack([corners, pad])
        # 截取前 N 个
        corners = corners[:num_points]

    # 3) 从像素坐标转换到归一化 [-1,1]
    xs_pix = corners[:, 0]
    ys_pix = corners[:, 1]
    xs = xs_pix / (W - 1) * 2 - 1
    ys = ys_pix / (H - 1) * 2 - 1
    coords = np.stack([xs, ys], axis=1)  # (N,2)

    # 4) clamp + atanh
    coords = np.clip(coords, -1 + eps, 1 - eps)
    raw_coords = np.arctanh(coords).astype(np.float32)

    return raw_coords

def fetch_color_from_image(image, coords):
    """
    image: [B, T, C, H, W]
    coords: [B, T, N, 2], normalized in [-1,1]
    return color: [B, T, N, C]
    """
    B, T, C, H, W = image.shape
    B_T = B * T
    img_flat = image.reshape(B_T, C, H, W)
    coords_flat = coords.reshape(B_T, -1, 2)  # [B*T, N, 2]
    # grid_sample expects [N, H, W] grid: [B*T, N, 1, 2]
    grid = coords_flat.unsqueeze(2)  # [B*T, N, 1, 2]
    sampled = F.grid_sample(
        img_flat,
        grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=False
    )  # [B*T, C, N, 1]
    sampled = sampled.squeeze(-1)  # [B*T, C, N]
    sampled = sampled.permute(0, 2, 1)  # [B*T, N, C]
    return sampled.reshape(B, T, -1, C)  # [B, T, N, C]

        
# class GaussianRenderFunction(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, coords, scale, rotation, grid, colors):
#         output, max_vals = predgs.forward(coords, scale, rotation, grid, colors)
#         ctx.save_for_backward(coords, scale, rotation, grid, colors, max_vals)
#         return output

#     @staticmethod
#     def backward(ctx, grad_output):
#         coords, scale, rotation, grid, colors, max_vals = ctx.saved_tensors
#         grad_coords, grad_scale, grad_rotation, grad_colors = predgs.backward(
#             coords, scale, rotation, grid, colors, grad_output, max_vals
#         )
#         # grid 不可导，用 None 占位
#         return grad_coords, grad_scale, grad_rotation, None, grad_colors

class GaussianRenderFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coords, scale, rotation, grid, colors):
        # —— 1) 先 clone 一份，避免后续原地改动污染原始输入 —— 
        coords_c   = coords.clone()
        scale_c    = scale.clone()
        rotation_c = rotation.clone()
        grid_c     = grid.clone()
        colors_c   = colors.clone()

        # —— 2) 调用底层 CUDA 前向 —— 
        output, max_vals = predgs.forward(
            coords_c, scale_c, rotation_c, grid_c, colors_c
        )

        # —— 3) 保存 for backward（保存的是 clone 后的张量） —— 
        ctx.save_for_backward(
            coords_c, scale_c, rotation_c, grid_c, colors_c, max_vals.clone()
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # —— 4) 取回 saved tensors —— 
        coords, scale, rotation, grid, colors, max_vals = ctx.saved_tensors

        # —— 5) 再次 clone，确保下面传给 predgs.backward 的张量不会触碰到 saved_tensors —— 
        coords_c   = coords.clone()
        scale_c    = scale.clone()
        rotation_c = rotation.clone()
        grid_c     = grid.clone()
        colors_c   = colors.clone()
        max_vals_c = max_vals.clone()

        # —— 6) 调用底层 CUDA 反向 —— 
        grad_coords, grad_scale, grad_rotation, grad_colors = predgs.backward(
            coords_c, scale_c, rotation_c,
            grid_c, colors_c,
            grad_output, max_vals_c
        )

        # grid 对用户不可导，用 None 占位
        return grad_coords, grad_scale, grad_rotation, None, grad_colors

class VectorizedGaussianRendererCuda(nn.Module):
    def __init__(self, image_size=(128, 128), kernel_size=21):
        super().__init__()
        self.H, self.W = image_size
        self.kernel_size = kernel_size

        x = torch.linspace(-5, 5, kernel_size)
        y = torch.linspace(-5, 5, kernel_size)
        xx, yy = torch.meshgrid(x, y, indexing='ij')
        grid = torch.stack([xx, yy], dim=-1)  # [K, K, 2]
        self.register_buffer("grid", grid)

        # —— 新增：预先构造 base_grid，用于单次 grid_sample —— 
        # normalized coordinates in [-1,1]
        xs = torch.linspace(-1, 1, self.W)
        ys = torch.linspace(-1, 1, self.H)
        grid_x, grid_y = torch.meshgrid(xs, ys, indexing='xy')  # [H, W]
        base_grid = torch.stack([grid_x, grid_y], dim=-1)       # [H, W, 2]
        # unsqueeze to [1, H, W, 2]
        self.register_buffer("base_grid", base_grid.unsqueeze(0))

        # xs = (torch.arange(self.W, dtype=torch.float32) + 0.5) / self.W * 2 - 1  # [W]
        # ys = (torch.arange(self.H, dtype=torch.float32) + 0.5) / self.H * 2 - 1  # [H]
        # grid_x, grid_y = torch.meshgrid(xs, ys, indexing='xy')        # [H,W]
        # base_grid = torch.stack([grid_x, grid_y], dim=-1)              # [H,W,2]
        # 存成 [1,H,W,2]
        # self.register_buffer("base_grid", base_grid.unsqueeze(0))

    def forward(self, coords, scale, rotation, colors):
        """
        coords:   [B, T, N, 2]
        scale:    [B, T, N, 2]
        rotation: [B, T, N]
        colors:   [B, T, N, C]
        Returns:  [B, T, C, H, W]
        """
        B, T, N, _ = coords.shape
        C = colors.shape[-1]
        K = self.kernel_size
        H, W = self.H, self.W
        device = coords.device
        
        coords = coords.reshape(B * T, N, 2)
        scale = scale.reshape(B * T, N, 2)
        rotation = rotation.reshape(B * T, N)
        colors = colors.reshape(B * T, N, C)
 
        grid_ = self.grid.to(device)

        # === CUDA Gaussian render ===
        gaussians = GaussianRenderFunction.apply(coords, scale, rotation, grid_, colors)  # [BT, N, C, K, K]
        # print(gaussians.shape)
        # print(coords.shape)
        # === Padding to HxW ===
        # 1) Padding 到 HxW，居中
        pad_h = self.H - K
        pad_w = self.W - K
        pad = (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2)
        # gauss_padded: [BT, N, C, H, W]
        gauss_padded = F.pad(gaussians, pad, value=0.0)

        # 2) Flatten 到 [P, C, H, W], P = BT * N
        P = B * T * N
        patches = gauss_padded.reshape(P, C, self.H, self.W).contiguous()

        # 4) 构造一次性 grid: [P, H, W, 2]
        base = self.base_grid.to(device)             # [1, H, W, 2]
        grid = base + coords.view(P, 1, 1, 2)       # broadcast to [P, H, W, 2]
        # grid = grid.contiguous().float()
        grid = grid.contiguous().float()
        # 5) 单次 grid_sample
        # Note: align_corners=False matches your original grid_sample call
        warped = F.grid_sample(patches.contiguous(), grid.contiguous(), align_corners=False)  # [P, C, H, W]
        # warped = F.grid_sample(patches.contiguous(), grid.contiguous(), align_corners=True)  # [P, C, H, W]

        # 6) reshape 回 [B, T, N, C, H, W], 再沿 N 求和
        out = warped.view(B, T, N, C, self.H, self.W).sum(dim=2)             # [B, T, C, H, W]
        # out = out.clamp(0,1) # 为了加强高频响应，如果这个作为最终输出，可以加clamp
        return out

# # grid sample
# class VectorizedGaussianRendererCuda(nn.Module):
#     def __init__(self, image_size=(128, 128), kernel_size=21):
#         super().__init__()
#         self.H, self.W = image_size
#         self.kernel_size = kernel_size

#         x = torch.linspace(-5, 5, kernel_size)
#         y = torch.linspace(-5, 5, kernel_size)
#         xx, yy = torch.meshgrid(x, y, indexing='ij')
#         grid = torch.stack([xx, yy], dim=-1)  # [K, K, 2]
#         self.register_buffer("grid", grid)

#     def forward(self, coords, scale, rotation, colors):
#         """
#         coords:   [B, T, N, 2]
#         scale:    [B, T, N, 2]
#         rotation: [B, T, N]
#         colors:   [B, T, N, C]
#         Returns:  [B, T, C, H, W]
#         """
#         B, T, N, _ = coords.shape
#         C = colors.shape[-1]
#         K = self.kernel_size
#         H, W = self.H, self.W
#         device = coords.device
        
#         coords = coords.reshape(B * T, N, 2)
#         scale = scale.reshape(B * T, N, 2)
#         rotation = rotation.reshape(B * T, N)
#         colors = colors.reshape(B * T, N, C)
 
#         grid_ = self.grid.to(device)

#         # === CUDA Gaussian render ===
#         gaussians = GaussianRenderFunction.apply(coords, scale, rotation, grid_, colors)  # [BT, N, C, K, K]
#         # print(gaussians.shape)
#         # print(coords.shape)
#         # === Padding to HxW ===
#         pad_h = H - K
#         pad_w = W - K
#         pad = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)

#         # gaussians = gaussians.unsqueeze(2)
#         gauss_padded = F.pad(gaussians, pad, value=0.0)  # [BT, N, C, K, K]

#         theta = torch.zeros(B * T * N, 2, 3, device=device)
#         theta[:, 0, 0] = 1
#         theta[:, 1, 1] = 1
#         theta[:, :, 2] = coords.reshape(B * T * N, 2)

#         grid = F.affine_grid(theta, size=(B * T * N, C, self.H, self.W), align_corners=True)
#         gauss_padded = gauss_padded.reshape(B * T * N, C, self.H, self.W)
#         warped = F.grid_sample(gauss_padded, grid, align_corners=False)

#         final = warped.reshape(B, T, N, C, self.H, self.W).sum(dim=2)

#         return final  # [B, T, C, H, W]




















class VectorizedGaussianRenderer(nn.Module):
    def __init__(self, image_size=(128, 128), kernel_size=21):
        super().__init__()
        self.H, self.W = image_size
        self.kernel_size = kernel_size
        x = torch.linspace(-5, 5, kernel_size)
        y = torch.linspace(-5, 5, kernel_size)
        xx, yy = torch.meshgrid(x, y, indexing='ij')
        self.register_buffer("grid", torch.stack([xx, yy], dim=-1))  # [K, K, 2]

        # —— 新增：预先构造 base_grid，用于单次 grid_sample —— 
        # normalized coordinates in [-1,1]
        xs = torch.linspace(-1, 1, self.W)
        ys = torch.linspace(-1, 1, self.H)
        grid_x, grid_y = torch.meshgrid(xs, ys, indexing='xy')  # [H, W]
        base_grid = torch.stack([grid_x, grid_y], dim=-1)       # [H, W, 2]
        # unsqueeze to [1, H, W, 2]
        self.register_buffer("base_grid", base_grid.unsqueeze(0))

    def forward(self, coords, scale, rotation, colors):
        B, T, N, _ = coords.shape
        C = colors.shape[-1]
        K = self.kernel_size
        device = coords.device

        coords = coords.reshape(B * T, N, 2)
        scale = scale.reshape(B * T, N, 2)
        rotation = rotation.reshape(B * T, N)
        colors = colors.reshape(B * T, N, C)

        grid = self.grid.reshape(1, 1, K, K, 2).expand(B * T, N, -1, -1, -1).to(device)

        cos, sin = torch.cos(rotation), torch.sin(rotation)
        R = torch.stack([torch.stack([cos, -sin], dim=-1),
                         torch.stack([sin,  cos], dim=-1)], dim=-2).reshape(B * T, N, 1, 1, 2, 2)
        S = torch.diag_embed(scale).reshape(B * T, N, 1, 1, 2, 2)
        cov = R @ S @ S @ R.transpose(-1, -2)
        cov += torch.eye(2, device=device).reshape(1, 1, 1, 1, 2, 2) * 1e-5
        inv_cov = torch.inverse(cov)

        diff = grid.unsqueeze(-1)
        z = diff.transpose(-1, -2) @ inv_cov @ diff
        z = z.squeeze(-1).squeeze(-1)
        det = torch.linalg.det(cov.squeeze(2).squeeze(2))
        norm = 1.0 / (2 * np.pi * torch.sqrt(det + 1e-6)).reshape(B * T, N, 1, 1)
        gauss = torch.exp(-0.5 * z) * norm
        gauss = gauss / (gauss.amax(dim=(2, 3), keepdim=True) + 1e-6)

        gauss = gauss.unsqueeze(2) * colors.unsqueeze(-1).unsqueeze(-1)  # [B*T, N, C, K, K]

        pad_h = self.H - K
        pad_w = self.W - K
        pad = (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2)
        # gauss_padded: [BT, N, C, H, W]
        gauss_padded = F.pad(gauss, pad, value=0.0)

        # 2) Flatten 到 [P, C, H, W], P = BT * N
        P = B * T * N
        patches = gauss_padded.reshape(P, C, self.H, self.W).contiguous()

        # 4) 构造一次性 grid: [P, H, W, 2]
        base = self.base_grid.to(device)             # [1, H, W, 2]
        grid = base + coords.view(P, 1, 1, 2)       # broadcast to [P, H, W, 2]
        # grid = grid.clamp(-1,1)
        # grid = grid/2
        grid = grid.contiguous().float()

        # grid = coords.view(P, self.H, self.W, 2)  # P 是批次数，H 和 W 是网格尺寸
        # grid = grid.contiguous().float()
        
        # 5) 单次 grid_sample
        # Note: align_corners=False matches your original grid_sample call
        warped = F.grid_sample(patches.contiguous(), grid.contiguous(), align_corners=True)  # [P, C, H, W]
        # warped = F.grid_sample(patches.contiguous(), grid.contiguous(), align_corners=True)  # [P, C, H, W]

        # 6) reshape 回 [B, T, N, C, H, W], 再沿 N 求和
        out = warped.view(B, T, N, C, self.H, self.W).sum(dim=2)             # [B, T, C, H, W]
        return out
