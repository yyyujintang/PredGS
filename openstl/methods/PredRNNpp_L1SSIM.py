"""PredRNN++ trained with the same L1+SSIM hybrid loss used by PredGS.

This is a fair-comparison baseline: vanilla PredRNN++ uses
``nn.MSELoss``, while PredGS+PredRNN++ uses ``(1-alpha)*L1 + alpha*SSIM_loss``.
Comparing them on the same MSE eval metric is loss/metric mismatched, which
makes the apparent gap meaningless. This subclass replaces the model's
internal ``MSE_criterion`` with the same L1+SSIM hybrid PredGS uses, on
unpatchified frames, so the comparison can be apples-to-apples.
"""
import torch.nn as nn

from openstl.utils import reshape_patch_back
from openstl.methods.base_method_predgs_pred import SSIM_loss

from .predrnnpp import PredRNNpp


class HybridL1SSIM(nn.Module):
    """Computes ``(1 - alpha) * L1 + alpha * SSIM_loss`` on unpatchified frames.

    PredRNN++'s internal forward calls ``self.MSE_criterion(next_frames,
    target)`` with both tensors in NHWC patchified layout
    ``[B, T, H/P, W/P, P*P*C]``. SSIM is not invariant to that reshape, so we
    must unpatchify before computing it.
    """

    def __init__(self, alpha, patch_size):
        super().__init__()
        self.alpha = alpha
        self.patch_size = patch_size
        self.l1 = nn.L1Loss()

    def forward(self, pred_patched, target_patched):
        # Both [B, T, H/P, W/P, P*P*C] -> unpatchify to [B, T, H, W, C].
        pred = reshape_patch_back(pred_patched, self.patch_size)
        target = reshape_patch_back(target_patched, self.patch_size)
        # NHWC -> NCHW (then flatten time for SSIM_loss).
        pred = pred.permute(0, 1, 4, 2, 3).contiguous()
        target = target.permute(0, 1, 4, 2, 3).contiguous()

        l1 = self.l1(pred, target)
        # Match PredGS.py:238 SSIM call exactly (default data_range=255).
        ssim = SSIM_loss(pred.flatten(0, 1), target.flatten(0, 1))
        return (1.0 - self.alpha) * l1 + self.alpha * ssim


class PredRNNpp_L1SSIM(PredRNNpp):
    """Vanilla PredRNN++ with the L1+SSIM hybrid loss baked into the model."""

    def __init__(self, args, device, steps_per_epoch):
        PredRNNpp.__init__(self, args, device, steps_per_epoch)
        # Replace the internal MSE criterion the model invokes during forward().
        self.model.MSE_criterion = HybridL1SSIM(
            alpha=args.alpha, patch_size=args.patch_size
        ).to(device)
