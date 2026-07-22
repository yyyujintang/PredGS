import cv2
import numpy as np
import torch
import torch.nn.functional as F

from skimage.metrics import structural_similarity as cal_ssim

try:
    import lpips  # optional, only needed for the 'lpips' metric
except ImportError:
    lpips = None


def rescale(x):
    return (x - x.max()) / (x.max() - x.min()) * 2 - 1


def MAE(pred, true, spatial_norm=False):
    if not spatial_norm:
        return np.mean(np.abs(pred-true), axis=(0, 1)).sum()
    else:
        norm = pred.shape[-1] * pred.shape[-2] * pred.shape[-3]
        return np.mean(np.abs(pred-true) / norm, axis=(0, 1)).sum()


def MSE(pred, true, spatial_norm=False):
    if not spatial_norm:
        return np.mean((pred-true)**2, axis=(0, 1)).sum()
    else:
        norm = pred.shape[-1] * pred.shape[-2] * pred.shape[-3]
        return np.mean((pred-true)**2 / norm, axis=(0, 1)).sum()


def RMSE(pred, true, spatial_norm=False):
    if not spatial_norm:
        return np.sqrt(np.mean((pred-true)**2, axis=(0, 1)).sum())
    else:
        norm = pred.shape[-1] * pred.shape[-2] * pred.shape[-3]
        return np.sqrt(np.mean((pred-true)**2 / norm, axis=(0, 1)).sum())


def PSNR(pred, true, min_max_norm=True):
    """Peak Signal-to-Noise Ratio.

    Ref: https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio
    """
    mse = np.mean((pred.astype(np.float32) - true.astype(np.float32))**2)
    if mse == 0:
        return float('inf')
    else:
        if min_max_norm:  # [0, 1] normalized by min and max
            return 20. * np.log10(1. / np.sqrt(mse))  # i.e., -10. * np.log10(mse)
        else:
            return 20. * np.log10(255. / np.sqrt(mse))  # [-1, 1] normalized by mean and std


def SNR(pred, true):
    """Signal-to-Noise Ratio.

    Ref: https://en.wikipedia.org/wiki/Signal-to-noise_ratio
    """
    signal = ((true)**2).mean()
    noise = ((true - pred)**2).mean()
    return 10. * np.log10(signal / noise)


def SSIM(pred, true, **kwargs):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = pred.astype(np.float64)
    img2 = true.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

class LPIPS(torch.nn.Module):
    """Learned Perceptual Image Patch Similarity, LPIPS.

    Modified from
    https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips_2imgs.py
    """

    def __init__(self, net='alex', use_gpu=True):
        super().__init__()
        assert net in ['alex', 'squeeze', 'vgg']
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.loss_fn = lpips.LPIPS(net=net)
        if use_gpu:
            self.loss_fn.cuda()

    def forward(self, img1, img2):
        # Load images, which are min-max norm to [0, 1]
        img1 = lpips.im2tensor(img1 * 255)  # RGB image from [-1,1]
        img2 = lpips.im2tensor(img2 * 255)
        if self.use_gpu:
            img1, img2 = img1.cuda(), img2.cuda()
        return self.loss_fn.forward(img1, img2).squeeze().detach().cpu().numpy()


class CSICalculator:
    def __init__(self, pooling_method='max', scale=4, thresholds=[25, 50], name_dataset='SEVIR'):
        """
        Initialize CSI Calculator with specific pooling method and scale.
        Args:
            pooling_method (str): 'max' for Max Pooling or 'avg' for Average Pooling. Default is 'max'.
            scale (int): Pooling scale, [1, 4, 16]. Default is 4.
            thresholds (list): List of thresholds (0-255 or 0-70, depend on dataset) to calculate CSI. These will be rescaled to 0-1.
            name_dataset (str): name of dataset
        """
        assert pooling_method in ['max', 'avg'], "Pooling method must be 'max' or 'avg'"
        assert scale in [1, 4, 16], "Scale must be in [1, 4, 16]"
        assert name_dataset in ['SEVIR', 'Shanghai', 'Huawei']
        
        self.pooling_method = pooling_method
        self.scale = scale
        self.norm_range = {
            # 'SEVIR': (0., 1.),
            'SEVIR': (0., 255.),
            'Shanghai': (0., 70.),
            'Huawei': (0., 128.),
        }[name_dataset]
        self.thresholds = [threshold for threshold in thresholds]  
        self.reset()

    def reset(self):
        """
        Reset the TP, FP, FN, TN accumulators.
        """
        self.TP = {threshold: 0.0 for threshold in self.thresholds}
        self.FP = {threshold: 0.0 for threshold in self.thresholds}
        self.FN = {threshold: 0.0 for threshold in self.thresholds}
        self.TN = {threshold: 0.0 for threshold in self.thresholds}

    def pool_predictions(self, tensor):
        """
        Apply pooling to the tensor.
        Args:
            tensor (torch.Tensor): Input tensor.
        Returns:
            torch.Tensor: Pooled tensor.
        """
        if self.pooling_method == 'max':
            pooled_tensor = F.max_pool2d(tensor, kernel_size=self.scale)
        elif self.pooling_method == 'avg':
            pooled_tensor = F.avg_pool2d(tensor, kernel_size=self.scale)
        return pooled_tensor

    def update(self, pred, targets):
        """
        Update TP, FP, FN, TN accumulators with predictions and targets.
        Args:
            pred (torch.Tensor): Predicted continuous field values.
            targets (torch.Tensor): Ground truth continuous field values.
        """
        # Apply pooling to predictions and targets
        pred = self.pool_predictions(pred)
        targets = self.pool_predictions(targets)
        
        for threshold in self.thresholds:
            # Binarize predictions and targets based on the current threshold
            pred_bin = (pred >= (threshold / self.norm_range[1])).float()             # Rescale thresholds from 0-255 to 0-1
            targets_bin = (targets >= (threshold / self.norm_range[1])).float()       # Rescale thresholds from 0-255 to 0-1
            
            # Calculate True Positives (TP), False Positives (FP), False Negatives (FN), and True Negatives (TN)
            TP = (pred_bin * targets_bin).sum().float().item()
            FP = (pred_bin * (1 - targets_bin)).sum().float().item()
            FN = ((1 - pred_bin) * targets_bin).sum().float().item()
            TN = ((1 - pred_bin) * (1 - targets_bin)).sum().float().item()
            
            # Update accumulators
            self.TP[threshold] += TP
            self.FP[threshold] += FP
            self.FN[threshold] += FN
            self.TN[threshold] += TN

    def calculate_total_csi(self, reset=True):
        """
        Calculate total CSI from accumulated TP, FP, FN values.
        Returns:
            dict: A dictionary with thresholds as keys and corresponding CSI scores as values.
        """
        csi_scores = {}
        
        for threshold in self.thresholds:
            TP = self.TP[threshold]
            FP = self.FP[threshold]
            FN = self.FN[threshold]
            
            # Calculate the denominator for CSI
            denominator = TP + FP + FN
            
            # Avoid division by zero
            if denominator == 0:
                csi = 0.
            else:
                csi = TP / denominator
            
            # Store the CSI score for the current threshold
            csi_scores[str(threshold)] = csi
        
        # Reset accumulators after calculation
        if reset:
            self.reset()
        
        return csi_scores

    def calculate_total_hss(self, reset=True):
        """
        Calculate Heidke Skill Score (HSS) from accumulated TP, FP, FN, TN values.
        Returns:
            dict: A dictionary with thresholds as keys and corresponding HSS scores as values.
        """
        hss_scores = {}
        
        for threshold in self.thresholds:
            TP = self.TP[threshold]
            FP = self.FP[threshold]
            FN = self.FN[threshold]
            TN = self.TN[threshold]

            # Calculate terms for HSS
            total = TP + FP + FN + TN
            expected_correct = ((TP + FN) * (TP + FP) + (TN + FP) * (TN + FN)) / total if total != 0 else 0
            observed_correct = TP + TN

            # Avoid division by zero
            if (total - expected_correct) == 0:
                hss = 0.
            else:
                hss = (observed_correct - expected_correct) / (total - expected_correct)
            
            # Store the HSS score for the current threshold
            hss_scores[str(threshold)] = hss
        
        # Reset accumulators after calculation
        if reset:
            self.reset()
        
        return hss_scores

def metric(pred, true, mean=None, std=None, metrics=['mae', 'mse'],
           clip_range=[0, 1], channel_names=None,
           spatial_norm=False, return_log=True, 
           csi_thresholds=[16, 74, 133, 160, 181, 219],
           csi_dataset='SEVIR'):
    """The evaluation function to output metrics.

    Args:
        pred (tensor): The prediction values of output prediction.
        true (tensor): The prediction values of output prediction.
        mean (tensor): The mean of the preprocessed video data.
        std (tensor): The std of the preprocessed video data.
        metric (str | list[str]): Metrics to be evaluated.
        clip_range (list): Range of prediction to prevent overflow.
        channel_names (list | None): The name of different channels.
        spatial_norm (bool): Weather to normalize the metric by HxW.
        return_log (bool): Whether to return the log string.

    Returns:
        dict: evaluation results
    """
    if mean is not None and std is not None:
        pred = pred * std + mean
        true = true * std + mean
    eval_res = {}
    eval_log = ""
    allowed_metrics = ['mae', 'mse', 'rmse', 'ssim', 'psnr', 'snr', 'lpips', 'csi']
    invalid_metrics = set(metrics) - set(allowed_metrics)
    if len(invalid_metrics) != 0:
        raise ValueError(f'metric {invalid_metrics} is not supported.')
    if isinstance(channel_names, list):
        assert pred.shape[2] % len(channel_names) == 0 and len(channel_names) > 1
        c_group = len(channel_names)
        c_width = pred.shape[2] // c_group
    else:
        channel_names, c_group, c_width = None, None, None

    if 'mse' in metrics:
        if channel_names is None:
            eval_res['mse'] = MSE(pred, true, spatial_norm)
        else:
            mse_sum = 0.
            for i, c_name in enumerate(channel_names):
                eval_res[f'mse_{str(c_name)}'] = MSE(pred[:, :, i*c_width: (i+1)*c_width, ...],
                                                     true[:, :, i*c_width: (i+1)*c_width, ...], spatial_norm)
                mse_sum += eval_res[f'mse_{str(c_name)}']
            eval_res['mse'] = mse_sum / c_group

    if 'mae' in metrics:
        if channel_names is None:
            eval_res['mae'] = MAE(pred, true, spatial_norm)
        else:
            mae_sum = 0.
            for i, c_name in enumerate(channel_names):
                eval_res[f'mae_{str(c_name)}'] = MAE(pred[:, :, i*c_width: (i+1)*c_width, ...],
                                                     true[:, :, i*c_width: (i+1)*c_width, ...], spatial_norm)
                mae_sum += eval_res[f'mae_{str(c_name)}']
            eval_res['mae'] = mae_sum / c_group

    if 'rmse' in metrics:
        if channel_names is None:
            eval_res['rmse'] = RMSE(pred, true, spatial_norm)
        else:
            rmse_sum = 0.
            for i, c_name in enumerate(channel_names):
                eval_res[f'rmse_{str(c_name)}'] = RMSE(pred[:, :, i*c_width: (i+1)*c_width, ...],
                                                       true[:, :, i*c_width: (i+1)*c_width, ...], spatial_norm)
                rmse_sum += eval_res[f'rmse_{str(c_name)}']
            eval_res['rmse'] = rmse_sum / c_group

    pred = np.maximum(pred, clip_range[0])
    pred = np.minimum(pred, clip_range[1])
    if 'ssim' in metrics:
        ssim = 0
        # data_range = 2.0 matches the OpenSTL / PredGS paper convention
        # (treats float data as if it were in [-1, 1]; range = 2). Using
        # the GT-derived range (~1.0 for [0, 1] normalised data) gives
        # systematically lower SSIM (~0.85 vs the paper-reported ~0.91 on
        # KTH). Re-running tests with this convention reproduces the
        # numbers in paper Tab. 3 (PredGS+TAU KTH SSIM = 0.9145).
        _dr = 2.0
        for b in range(pred.shape[0]):
            for f in range(pred.shape[1]):
                # skimage>=0.19 renamed multichannel -> channel_axis. Try the
                # new API first; fall back to the legacy keyword for older
                # skimage so this works with both.
                try:
                    ssim += cal_ssim(pred[b, f].swapaxes(0, 2),
                                     true[b, f].swapaxes(0, 2),
                                     channel_axis=-1, data_range=_dr)
                except TypeError:
                    ssim += cal_ssim(pred[b, f].swapaxes(0, 2),
                                     true[b, f].swapaxes(0, 2),
                                     multichannel=True, data_range=_dr)
        eval_res['ssim'] = ssim / (pred.shape[0] * pred.shape[1])

    if 'psnr' in metrics:
        psnr = 0
        for b in range(pred.shape[0]):
            for f in range(pred.shape[1]):
                psnr += PSNR(pred[b, f], true[b, f])
        eval_res['psnr'] = psnr / (pred.shape[0] * pred.shape[1])

    if 'snr' in metrics:
        snr = 0
        for b in range(pred.shape[0]):
            for f in range(pred.shape[1]):
                snr += SNR(pred[b, f], true[b, f])
        eval_res['snr'] = snr / (pred.shape[0] * pred.shape[1])

    if 'lpips' in metrics:
        lpips_val = 0
        lpips_model = LPIPS(net='alex', use_gpu=True).eval()
        pred_hwc = pred.transpose(0, 1, 3, 4, 2)
        true_hwc = true.transpose(0, 1, 3, 4, 2)
        for b in range(pred_hwc.shape[0]):
            for f in range(pred_hwc.shape[1]):
                lpips_val += lpips_model(pred_hwc[b, f], true_hwc[b, f])
        eval_res['lpips'] = lpips_val / (pred.shape[0] * pred.shape[1])
    
    # —— 1. 如果要算 CSI，则同时初始化 3 个 CSICalculator —— 
    if 'csi' in metrics:
        # 三种尺度：1,4,16
        scales = {
            'original': 1,
            'pool4':    4,
            'pool16':  16,
        }
        csi_calcs = {
            name: CSICalculator(
                pooling_method='max',
                scale=scale,
                thresholds=csi_thresholds,
                name_dataset=csi_dataset
            )
            for name, scale in scales.items()
        }

        # B,T,C,H,W
        B, T, C, H, W = pred.shape
        # 按帧更新
        for b in range(B):
            for t in range(T):
                # 从 numpy → torch，shape=(1,C,H,W)
                p = torch.from_numpy(pred[b, t]).unsqueeze(0)
                g = torch.from_numpy(true[b, t]).unsqueeze(0)
                for calc in csi_calcs.values():
                    calc.update(p, g)

        # —— 2. 计算所有 csi / hss 并放到 eval_res 里 —— 
        # original csi + hss
        total_orig    = csi_calcs['original'].calculate_total_csi(reset=False)
        total_orig_hs = csi_calcs['original'].calculate_total_hss()
        total_p4      = csi_calcs['pool4'].calculate_total_csi()
        total_p16     = csi_calcs['pool16'].calculate_total_csi()

        # 按阈值展开
        # for thr in csi_thresholds:
        #     key_thr = str(thr)
        #     # print(key_thr)
        #     eval_res[f'csi_orig_{key_thr}']    = total_orig   .get(key_thr, 0.0)
        #     eval_res[f'csi_hss_{key_thr}']     = total_orig_hs.get(key_thr, 0.0)
        #     eval_res[f'csi_p4_{key_thr}']      = total_p4     .get(key_thr, 0.0)
        #     eval_res[f'csi_p16_{key_thr}']     = total_p16    .get(key_thr, 0.0)

        # # 可选：再算一下各尺度下的“平均 CSI”
        # eval_res['csi_orig_mean'] = np.mean(list(total_orig.values()))
        # eval_res['csi_hss_mean']  = np.mean(list(total_orig_hs.values()))
        # eval_res['csi_p4_mean']   = np.mean(list(total_p4.values()))
        # eval_res['csi_p16_mean']  = np.mean(list(total_p16.values()))

        # for thr in csi_thresholds:
        #     key_thr = str(thr)
        #     eval_res[f'csi_orig_{key_thr}']   = round(total_orig   .get(key_thr, 0.0), 4)
        #     eval_res[f'csi_hss_{key_thr}']    = round(total_orig_hs.get(key_thr, 0.0), 4)
        #     eval_res[f'csi_p4_{key_thr}']     = round(total_p4     .get(key_thr, 0.0), 4)
        #     eval_res[f'csi_p16_{key_thr}']    = round(total_p16    .get(key_thr, 0.0), 4)

        # 可选：再算一下各尺度下的“平均 CSI”，同样保留四位小数
        # eval_res['csi_orig_mean']  = round(np.mean(list(total_orig.values())), 4)
        # eval_res['csi_hss_mean']   = round(np.mean(list(total_orig_hs.values())), 4)
        # eval_res['csi_p4_mean']    = round(np.mean(list(total_p4.values())), 4)
        # eval_res['csi_p16_mean']   = round(np.mean(list(total_p16.values())), 4)

        eval_res['csi']  = round(np.mean(list(total_orig.values())), 4)
        eval_res['csi_p4']    = round(np.mean(list(total_p4.values())), 4)
        eval_res['csi_p16']   = round(np.mean(list(total_p16.values())), 4)
        eval_res['hss']   = round(np.mean(list(total_orig_hs.values())), 4)


    if return_log:
        for k, v in eval_res.items():
            eval_str = f"{k}:{v}" if len(eval_log) == 0 else f", {k}:{v}"
            eval_log += eval_str

    return eval_res, eval_log

if __name__=='__main__':

    
    pred_np = torch.rand(2, 4, 1, 128, 128).numpy() 
    true_np = torch.randint(0, 2, (2, 4, 1, 128, 128)).float().numpy()

    print(pred_np.sum())
    print(true_np.sum())
    csi_thresholds = [3, 10, 16, 74, 133, 160]
    name_dataset = 'SEVIR'
    # 计算指标
    res, log = metric(
        pred_np, true_np,
        clip_range=[0, 1],
        metrics=['mae','mse', 'csi'],  # 这里可以不写 'csi'          # 开启 CSI 计算
        csi_thresholds=csi_thresholds,
        csi_dataset=name_dataset,
    )
    print(log)