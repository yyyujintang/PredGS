# Copyright (c) CAIRI AI Lab. All rights reserved

from .convlstm import ConvLSTM
from .crevnet import CrevNet
from .e3dlstm import E3DLSTM
from .mau import MAU
from .mim import MIM
from .phydnet import PhyDNet
from .prednet import PredNet
from .predrnn import PredRNN
from .predrnnpp import PredRNNpp
from .predrnnv2 import PredRNNv2
from .simvp import SimVP
from .tau import TAU
from .dmvfn import DMVFN
from .PredFormer import PredFormer
from .rsp import RSP
from .PredGS import PredGS
from .PredRNNpp_L1SSIM import PredRNNpp_L1SSIM
from .PredRNN_L1SSIM import PredRNN_L1SSIM
from .TAU_L2reg import TAU_L2reg

method_maps = {
    'convlstm': ConvLSTM,
    'crevnet': CrevNet,
    'e3dlstm': E3DLSTM,
    'mau': MAU,
    'mim': MIM,
    'phydnet': PhyDNet,
    'prednet': PredNet,
    'predrnn': PredRNN,
    'predrnnpp': PredRNNpp,
    'predrnnpp_l1ssim': PredRNNpp_L1SSIM,
    'predrnn_l1ssim': PredRNN_L1SSIM,
    'predrnnv2': PredRNNv2,
    'simvp': SimVP,
    'tau': TAU,
    'tau_l2reg': TAU_L2reg,
    'dmvfn': DMVFN,
    'predformer': PredFormer,
    'rsp': RSP,
    'predgs': PredGS,
}

__all__ = [
    'method_maps', 'ConvLSTM', 'CrevNet', 'E3DLSTM', 'MAU', 'MIM',
    'PredRNN', 'PredRNNpp', 'PredRNNpp_L1SSIM', 'PredRNNv2', 'PhyDNet',
    'PredNet', 'SimVP', 'TAU', 'TAU_L2reg', 'PredFormer', 'RSP', 'PredGS',
    'PredRNN_L1SSIM'
]