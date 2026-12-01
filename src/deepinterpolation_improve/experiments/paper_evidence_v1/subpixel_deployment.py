"""Deploy the plain TMASR residual without materializing the input pixel unshuffle."""
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import pad_to_even
from .models import SubpixelResidualUNet


class SubpixelDeployment(nn.Module):
    """Inference copy for the standard factor-two network with a temporal mean anchor."""
    def __init__(self,trained,*,fold_first):
        super().__init__()
        if (type(trained) is not SubpixelResidualUNet or not isinstance(trained.low_resolution_mixer, nn.Identity)
                or trained.detail_correction is not None or trained.highpass_projection is not None):
            raise ValueError("Subpixel deployment requires the mean anchor and the plain subpixel input path.")
        self.trunk=deepcopy(trained.residual_model)
        self.fold_first=fold_first
        if fold_first:
            layers=self.trunk.encoder[0].layers
            conv=layers[0]
            width,channels=conv.out_channels,conv.in_channels//4
            folded=nn.Conv2d(channels,width,6,stride=2,padding=2,bias=conv.bias is not None,
                             device=conv.weight.device,dtype=conv.weight.dtype)
            with torch.no_grad():
                mapped=conv.weight.reshape(width,channels,2,2,3,3).permute(0,1,4,2,5,3)
                folded.weight.copy_(mapped.reshape(width,channels,6,6))
                if conv.bias is not None:
                    folded.bias.copy_(conv.bias)
            layers[0]=folded

    def forward(self,x):
        x,shape=pad_to_even(x)
        inputs=x if self.fold_first else F.pixel_unshuffle(x,2)
        out=x.mean(1,keepdim=True)+F.pixel_shuffle(self.trunk(inputs),2)
        return out[...,:shape[0],:shape[1]]
