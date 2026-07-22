"""TAU trained with the original L2+diff_div_reg loss (paper Tab.6 baseline).

The shipped ``tau.py`` has the regularizer line commented out (line 124 uses
``loss = self.criterion(pred_y, batch_y)`` only). This subclass restores the
original TAU paper formulation:

    loss = MSE(pred, target) + alpha * diff_div_reg(pred, target)

Used for the mode-selection analysis on TaxiBJ where we need a real,
separately-trained TAU baseline (rather than the PredGS pixel-branch
``Y`` shortcut). ``alpha`` is taken from ``args.alpha``.
"""
import time

import torch
from timm.utils import AverageMeter
from tqdm import tqdm

from openstl.utils import reduce_tensor

from .tau import TAU


class TAU_L2reg(TAU):
    """TAU with MSE + alpha * diff_div_reg training loss."""

    def train_one_epoch(self, runner, train_loader, epoch, num_updates,
                        eta=None, **kwargs):
        """Train the model with train_loader (L2 + alpha * diff_div_reg)."""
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
                # paper-Tab.6 "TAU + L2 + reg" loss
                loss = (self.criterion(pred_y, batch_y)
                        + self.args.alpha * self.diff_div_reg(pred_y, batch_y))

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

            end = time.time()

        if hasattr(self.model_optim, 'sync_lookahead'):
            self.model_optim.sync_lookahead()

        return num_updates, losses_m, eta
