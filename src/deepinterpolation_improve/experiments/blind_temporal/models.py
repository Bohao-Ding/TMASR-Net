from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..paper_evidence_v1.blocks import DoubleConv, pad_to_even
from ..paper_evidence_v1.models import SubpixelResidualUNet


def time_offsets(window: int) -> tuple[int, ...]:
    if window not in (1, 2, 4):
        raise ValueError("The registered pilot windows are 1, 2 and 4.")
    return tuple(range(-window, 0)) + tuple(range(1, window + 1))


def constrained_weights(cost: torch.Tensor, curvature: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Solve min a'Da + rho(a'v)^2 subject to sum(a)=1, sum(tau*a)=0.

    cost: [B,T,1,H,W]; curvature: [B,1,H,W]; tau: [T].
    The solve and all temporal reductions run in FP32, including under AMP.
    D is a learned positive cost, not a calibrated noise covariance.
    """
    with torch.autocast(device_type=cost.device.type, enabled=False):
        d = cost.float()
        rho = curvature.float().unsqueeze(1)
        t = tau.float().view(1, -1, 1, 1, 1)
        if d.shape[1] == 2:
            # The two constraints uniquely specify [1/2, 1/2].
            return d * 0.0 + rho * 0.0 + 0.5
        inv = d.reciprocal()
        v = t.square()
        iv = inv * v
        factor = rho / (1.0 + rho * (iv * v).sum(dim=1, keepdim=True))
        u0 = inv - iv * factor * iv.sum(dim=1, keepdim=True)
        u1 = inv * t - iv * factor * (iv * t).sum(dim=1, keepdim=True)
        g00 = u0.sum(dim=1, keepdim=True)
        g01 = u1.sum(dim=1, keepdim=True)
        g11 = (u1 * t).sum(dim=1, keepdim=True)
        determinant = g00 * g11 - g01.square()
        a = (u0 * g11 - u1 * g01) / determinant
        # Correct FP32 reduction roundoff in the two orthogonal constraints.
        a = a + (1.0 - a.sum(dim=1, keepdim=True)) / d.shape[1]
        a = a - t * (a * t).sum(dim=1, keepdim=True) / t.square().sum()
        return a


def polynomial_weights(window: int) -> torch.Tensor:
    t = torch.tensor(time_offsets(window), dtype=torch.float64) / window
    basis = torch.stack([torch.ones_like(t), t] + ([t.square()] if window > 1 else []), dim=1)
    target = torch.zeros(basis.shape[1], dtype=torch.float64)
    target[0] = 1.0
    return (basis @ torch.linalg.solve(basis.T @ basis, target)).float()


class TemporalEstimator(nn.Module):
    def __init__(self, channels: int, window: int, mode: str):
        super().__init__()
        self.mode = mode
        self.register_buffer("tau", torch.tensor(time_offsets(window), dtype=torch.float32) / window)
        self.register_buffer("fixed", polynomial_weights(window))
        if mode in ("constrained", "no_curvature"):
            self.cost_head = nn.Conv2d(channels, 1, 1)
            nn.init.zeros_(self.cost_head.weight)
            nn.init.constant_(self.cost_head.bias, -1.3862943611198906)
        else:
            self.cost_head = None
        if mode in ("constrained", "unit_cost"):
            self.curvature_head = nn.Sequential(nn.Conv2d(3 * channels, 4, 1), nn.ReLU(), nn.Conv2d(4, 1, 1))
            nn.init.zeros_(self.curvature_head[-1].weight)
            nn.init.constant_(self.curvature_head[-1].bias, -6.0)
        else:
            self.curvature_head = None

    def single_frame_cost(self, feature: torch.Tensor) -> torch.Tensor:
        if self.cost_head is None:
            return torch.ones_like(feature[:, :1], dtype=torch.float32)
        # Bound the condition number without claiming calibrated variances.
        return 0.25 + 3.75 * torch.sigmoid(self.cost_head(feature).float())

    def curvature(self, features: torch.Tensor) -> torch.Tensor:
        if self.curvature_head is None:
            return torch.zeros_like(features[:, 0, :1], dtype=torch.float32)
        with torch.autocast(device_type=features.device.type, enabled=False):
            basis = torch.stack((torch.ones_like(self.tau), self.tau, self.tau.square())).float()
            # One contraction computes the three moments without separately
            # materialising feature*tau and feature*tau**2 at every scale.
            moments = torch.einsum("kt,btchw->bkchw", basis / features.shape[1], features.float())
            moments = moments.flatten(1, 2)
        return F.softplus(self.curvature_head(moments.to(features.dtype)).float())

    def weights(self, features: torch.Tensor, costs: torch.Tensor) -> torch.Tensor:
        batch, frames, _, height, width = features.shape
        if self.mode == "polynomial":
            return self.fixed.view(1, frames, 1, 1, 1).expand(batch, frames, 1, height, width).float()
        return constrained_weights(costs, self.curvature(features), self.tau)


@dataclass
class EncodedFrame:
    phases: torch.Tensor
    features: tuple[torch.Tensor, ...]
    costs: tuple[torch.Tensor, ...]
    original_shape: tuple[int, int]


class BlindTemporalUNet(nn.Module):
    """Independent spatial features plus a centre-excluded temporal operator."""

    def __init__(self, window: int = 2, mode: str = "constrained"):
        super().__init__()
        if mode not in ("constrained", "learned", "polynomial", "no_curvature", "unit_cost"):
            raise ValueError(f"Unknown temporal mode: {mode}")
        self.window = window
        self.offsets = time_offsets(window)
        self.mode = mode
        widths = (8, 16, 24, 32)
        self.encoder = nn.ModuleList([DoubleConv(a, b) for a, b in zip((4, 8, 16, 24), widths)])
        self.decoder = nn.ModuleList([DoubleConv(56, 24), DoubleConv(40, 16), DoubleConv(24, 8)])
        self.output = nn.Conv2d(8, 4, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        if mode == "learned":
            self.fusions = nn.ModuleList([nn.Conv2d(2 * window * c, c, 1) for c in widths])
            self.estimators = nn.ModuleList()
        else:
            self.fusions = nn.ModuleList()
            self.estimators = nn.ModuleList([TemporalEstimator(c, window, mode) for c in widths])

    def encode_frame(self, frame: torch.Tensor) -> EncodedFrame:
        if frame.ndim != 4 or frame.shape[1] != 1:
            raise ValueError("encode_frame expects [B,1,H,W].")
        padded, shape = pad_to_even(frame)
        phases = F.pixel_unshuffle(padded, 2).contiguous(memory_format=torch.channels_last)
        features = []
        costs = []
        current = phases
        for index, block in enumerate(self.encoder):
            if index:
                current = F.max_pool2d(current, 2)
            current = block(current)
            features.append(current)
            if self.mode != "learned":
                costs.append(self.estimators[index].single_frame_cost(current))
        return EncodedFrame(phases, tuple(features), tuple(costs), shape)

    def _decode(self, phases, features, costs, shape):
        merged = []
        anchor_weights = None
        all_weights = None
        if self.mode not in ("learned", "polynomial"):
            # All scales have the same temporal constraints. Batch their pixels
            # into one solve to reduce small CUDA launches without changing it.
            flat_costs = torch.cat([cost.flatten(3) for cost in costs], dim=3).unsqueeze(3)
            curvatures = [est.curvature(stack) for est, stack in zip(self.estimators, features)]
            flat_curvature = torch.cat([rho.flatten(2) for rho in curvatures], dim=2).unsqueeze(2)
            solved = constrained_weights(flat_costs, flat_curvature, self.estimators[0].tau)
            sizes = [stack.shape[-2] * stack.shape[-1] for stack in features]
            all_weights = [a.reshape(stack.shape[0], stack.shape[1], 1, *stack.shape[-2:])
                           for a, stack in zip(solved.split(sizes, dim=-1), features)]
        for index, stack in enumerate(features):
            if self.mode == "learned":
                merged.append(self.fusions[index](stack.flatten(1, 2)))
            else:
                weights = (self.estimators[index].weights(stack, costs[index])
                           if all_weights is None else all_weights[index])
                merged.append((weights * stack.float()).sum(1).to(stack.dtype))
                if index == 0:
                    anchor_weights = weights
        anchor = phases.float().mean(1) if anchor_weights is None else (anchor_weights * phases.float()).sum(1)
        current = merged[-1]
        for block, skip in zip(self.decoder, reversed(merged[:-1])):
            current = F.interpolate(current, size=skip.shape[-2:], mode="nearest")
            current = block(torch.cat((current, skip), dim=1))
        result = F.pixel_shuffle(anchor + self.output(current).float(), 2)
        return result[..., :shape[0], :shape[1]]

    def decode_frames(self, frames: list[EncodedFrame]) -> torch.Tensor:
        if len(frames) != len(self.offsets):
            raise ValueError("Expected exactly the registered centre-excluded window.")
        if any(frame.original_shape != frames[0].original_shape for frame in frames):
            raise ValueError("All neighbours must have the same spatial shape.")
        return self._decode(
            torch.stack([x.phases for x in frames], dim=1),
            tuple(torch.stack([x.features[k] for x in frames], dim=1) for k in range(4)),
            tuple(torch.stack([x.costs[k] for x in frames], dim=1) for k in range(len(frames[0].costs))),
            frames[0].original_shape,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != len(self.offsets):
            raise ValueError("forward expects [B,2w,H,W], ordered past to future without centre.")
        batch, frames, height, width = x.shape
        if not self.training:
            # Match the cache's single-frame convolution batch/layout exactly.
            # Training still batches independent frames for efficient gradients.
            return self.decode_frames([self.encode_frame(x[:, i:i+1]) for i in range(frames)])
        encoded = self.encode_frame(x.reshape(batch * frames, 1, height, width))
        reshape = lambda value: value.reshape(batch, frames, *value.shape[1:])
        return self._decode(reshape(encoded.phases), tuple(map(reshape, encoded.features)),
                            tuple(map(reshape, encoded.costs)), encoded.original_shape)


def create_model(name: str, window: int = 2) -> nn.Module:
    if name == "g4":
        return SubpixelResidualUNet(2 * window)
    return BlindTemporalUNet(window, name)
