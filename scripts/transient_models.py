"""Centre-frame innovations for an unchanged temporal predictor."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cuda_supplement_common import OFFSETS, MovieBatch, train_model
from deepinterpolation_improve.experiments.paper_evidence_v1.models import SubpixelResidualUNet

NEAREST = (-1, 1)


class DirectSubpixel(SubpixelResidualUNet):
    """Identical trainable branch and output initialization, without the mean bypass."""

    def _anchor(self, values):
        return torch.zeros_like(values[:, :1])


def train_variant(name, seed, training, validation, mean, std, epochs, directory):
    offsets = NEAREST if name == "Near" else OFFSETS
    cls = SubpixelResidualUNet if name == "Near" else DirectSubpixel
    train = MovieBatch(training, mean, std, offsets)
    val = MovieBatch(validation, mean, std, offsets)

    def factory():
        return cls(len(offsets)).cuda().to(memory_format=torch.channels_last)

    return train_model(name, seed, train, val, epochs, directory, factory=factory)


def load_temporal(path):
    model = SubpixelResidualUNet(4).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path, weights_only=True)["model"])
    return model.eval()


def rings(device, dtype, vertical_only=False):
    filters = torch.zeros((2, 1, 5, 5), device=device, dtype=dtype)
    if vertical_only:
        filters[0, 0, (1, 3), 2] = 0.5
        filters[1, 0, (0, 4), 2] = 0.5
        return filters
    for y, x in ((1, 2), (3, 2), (2, 1), (2, 3)):
        filters[0, 0, y, x] = 0.25
    for y, x in ((0, 0), (0, 2), (0, 4), (2, 0), (2, 4), (4, 0), (4, 2), (4, 4)):
        filters[1, 0, y, x] = 0.125
    return filters


def ring_filter(value, kernel):
    return F.conv2d(value, kernel, padding=2)


def bounded_fit(gram, target):
    """Solve two-coefficient least squares on w>=0 and sum(w)<=1."""
    a, b = gram[0]
    c = gram[1, 1]
    axis_0 = np.clip(target[0] / a, 0, 1)
    axis_1 = np.clip(target[1] / c, 0, 1)
    edge = np.clip((target[0] - target[1] + c - b) / (a + c - 2*b), 0, 1)
    candidates = [np.zeros(2), np.array([axis_0, 0]), np.array([0, axis_1]), np.array([edge, 1-edge])]
    interior = np.linalg.lstsq(gram, target, rcond=None)[0]
    if min(interior) >= 0 and sum(interior) <= 1:
        candidates.append(interior)
    return min(candidates, key=lambda value: value @ gram @ value - 2 * value @ target).tolist()


@torch.inference_mode()
def fit_innovation(raw, base, std, margin=4, *, vertical_only=False, reference=None):
    """Fit from held-out noisy pixels on the development block only."""
    grams = np.zeros((2, 2), dtype=np.float64)
    rhs = np.zeros(2, dtype=np.float64)
    kernel = rings("cuda", torch.float32, vertical_only)
    for start in range(0, len(raw), 16):
        end = start + 16
        difference = torch.as_tensor(raw[start:end].astype(np.float32) - base[start:end],
                                     device="cuda")[:, None] / std
        filtered = ring_filter(difference, kernel)
        if reference is None:
            target_image = difference
        else:
            target_image = torch.as_tensor(reference[start:end] - base[start:end],
                                           device="cuda")[:, None] / std
        target = target_image[:, :, margin:-margin, margin:-margin].reshape(-1).double()
        features = filtered[:, :, margin:-margin, margin:-margin].permute(1, 0, 2, 3).reshape(2, -1).double()
        grams += (features @ features.T).cpu().numpy()
        rhs += (features @ target).cpu().numpy()
    return bounded_fit(grams, rhs)


@torch.inference_mode()
def correct(raw, base, weights, *, full_frame=False, vertical_only=False):
    kernel = torch.einsum("n,nchw->chw", torch.tensor(weights, device="cuda"),
                          rings("cuda", torch.float32, vertical_only))[None]
    output = np.empty_like(base)
    for start in range(0, len(raw), 16):
        end = start + 16
        previous = torch.as_tensor(base[start:end], device="cuda")[:, None]
        current = torch.as_tensor(raw[start:end].astype(np.float32), device="cuda")[:, None]
        delta = current - previous
        change = delta * sum(weights) if full_frame else ring_filter(delta, kernel)
        output[start:end] = (previous + change)[:, 0].cpu().numpy()
    return output


class InnovationPredictor(nn.Module):
    """Fused spatial kernel for same-frame neighbours of the temporal residual."""

    def __init__(self, temporal, weights, vertical_only=False):
        super().__init__()
        self.temporal = temporal
        filters = rings("cpu", torch.float32, vertical_only)
        kernel = torch.einsum("n,nchw->chw", torch.tensor(weights), filters)[None]
        self.register_buffer("kernel", kernel)

    def forward(self, window):
        prediction = self.temporal(window[:, :-1].contiguous(memory_format=torch.channels_last))
        return prediction + ring_filter(window[:, -1:] - prediction, self.kernel)
