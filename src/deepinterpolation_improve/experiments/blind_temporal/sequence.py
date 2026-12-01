from __future__ import annotations

from collections.abc import Callable

import torch

from .models import BlindTemporalUNet, EncodedFrame


class SequencePredictor:
    """Inference-only cache of single-frame values, features and cost heads.

    The caller supplies a stable recording/checkpoint identity and frozen
    training normalisation. Changing weights through load_state_dict or an
    optimizer invalidates the cache automatically via tensor version counters.
    Mutating parameters through .data is unsupported, as in PyTorch autograd.
    """

    def __init__(self, model: BlindTemporalUNet):
        self.model = model
        self.cache: dict[int, EncodedFrame] = {}
        self.identity = None
        self.last_centre = None
        self.encoded_count = 0

    def clear(self):
        self.cache.clear()
        self.identity = None
        self.last_centre = None

    @torch.no_grad()
    def predict(self, fetch: Callable[[int], torch.Tensor], centre: int, *,
                recording: str, normalization: tuple[float, float],
                shape: tuple[int, int], checkpoint: str) -> torch.Tensor:
        if self.model.training:
            raise RuntimeError("SequencePredictor is inference-only; call model.eval().")
        mean, std = normalization
        if std <= 0:
            raise ValueError("Frozen normalization std must be positive.")
        parameter = next(self.model.parameters())
        identity = (recording, normalization, shape, checkpoint, parameter.device, parameter.dtype,
                    torch.is_autocast_enabled(parameter.device.type),
                    torch.get_autocast_dtype(parameter.device.type),
                    tuple(p._version for p in self.model.parameters()),
                    tuple(b._version for b in self.model.buffers()))
        if identity != self.identity or (self.last_centre is not None and centre != self.last_centre + 1):
            self.clear()
        self.identity = identity
        w = self.model.window
        self.cache = {i: value for i, value in self.cache.items() if centre - w <= i <= centre + w}
        selected = []
        for offset in self.model.offsets:
            index = centre + offset
            if index not in self.cache:
                raw = torch.as_tensor(fetch(index))
                if tuple(raw.shape) != shape:
                    raise ValueError("Reader shape differs from the declared recording shape.")
                frame = ((raw.float() - mean) / std).to(parameter.device, dtype=parameter.dtype)[None, None]
                frame = frame.contiguous(memory_format=torch.channels_last)
                self.cache[index] = self.model.encode_frame(frame)
                self.encoded_count += 1
            selected.append(self.cache[index])
        self.last_centre = centre
        return self.model.decode_frames(selected)
