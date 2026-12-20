"""Frozen two-map TMASR-Net inference (manuscript Sections 2.2–2.3)."""

import torch
from torch import nn
from torch.nn import functional as F

from .experiments.paper_evidence_v1.models import SubpixelResidualUNet
from .experiments.paper_evidence_v1.subpixel_deployment import SubpixelDeployment


class TMASRNet(nn.Module):
    """Convert a trained 60-neighbour subpixel model without modifying its weights."""

    def __init__(self, trained: SubpixelResidualUNet):
        super().__init__()
        self.trunk = SubpixelDeployment(trained, fold_first=True).trunk
        layers = self.trunk.encoder[0].layers
        first = layers[0]
        weight = first.weight.detach()
        if weight.shape != (8, 60, 6, 6):
            raise ValueError("Expected the 60-neighbour paper_subpixel_b8d3_mse model.")

        # Rows index temporal offsets. The second direction is orthogonal to the mean.
        matrix = weight.transpose(0, 1).reshape(60, -1).double()
        left, _, _ = torch.linalg.svd(matrix - matrix.mean(0), full_matrices=False)
        contrast = left[:, 0]
        basis = torch.stack([torch.ones_like(contrast) / 60**0.5, contrast]).to(weight)
        self.register_buffer("basis", basis)
        spatial = nn.Conv2d(2, 8, 6, stride=2, padding=2).to(weight)
        with torch.no_grad():
            spatial.weight.copy_(torch.einsum("ocij,kc->okij", weight, basis))
            spatial.bias.copy_(first.bias)
        layers[0] = spatial

        # Offsets -6,...,-1,+1,...,+6. The target never enters the stack.
        short = weight.new_tensor([6, 10, 12, 12, 10, 6] * 2) / 112
        self.register_buffer("short", short.view(1, 12, 1, 1))
        axis = torch.arange(-9, 10, dtype=weight.dtype, device=weight.device)
        gaussian = (-axis.square() / 18).softmax(0)
        self.register_buffer("g", gaussian.view(1, 1, 1, 19))
        self.requires_grad_(False)
        self.eval()

    def _smooth(self, image: torch.Tensor) -> torch.Tensor:
        row = F.conv2d(F.pad(image, (9, 9, 0, 0), mode="reflect"), self.g)
        return F.conv2d(F.pad(row, (0, 0, 9, 9), mode="reflect"), self.g.transpose(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map standardized [B, 60, H, W] neighbours to [B, 1, H, W]."""
        if x.ndim != 4 or x.shape[1] != 60:
            raise ValueError("Expected [batch, 60, height, width].")
        if any(n < 16 or n % 2 for n in x.shape[-2:]):
            raise ValueError("Height and width must be even and at least 16.")
        mean = x.mean(1, keepdim=True)
        maps = F.conv2d(x, self.basis[:, :, None, None])
        residual = F.pixel_shuffle(self.trunk(maps), 2)
        change = self._smooth(F.conv2d(x[:, 24:36], self.short) - mean)
        missing = torch.clamp(
            change - self._smooth(residual), min=change.clamp_max(0), max=change.clamp_min(0)
        )
        return mean + residual + 0.25 * missing
