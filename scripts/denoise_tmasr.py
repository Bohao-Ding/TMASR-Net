"""Reconstruct the interior of a low-signal [time, height, width] NumPy movie."""

import argparse
from pathlib import Path

import numpy as np
import torch

from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant
from deepinterpolation_improve.tmasr import TMASRNet


def load_model(checkpoint: Path) -> TMASRNet:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    trained = create_variant("paper_subpixel_b8d3_mse", input_channels=60)
    trained.load_state_dict(state["model"])
    return TMASRNet(trained)


@torch.inference_mode()
def reconstruct(model, movie, output, mean, std, batch_size):
    """Output index i corresponds to source centre i + 30."""
    device = model.basis.device
    offsets = np.r_[-30:0, 1:31]
    for start in range(0, len(output), batch_size):
        stop = min(len(output), start + batch_size)
        centres = np.arange(start, stop) + 30
        stack = movie[centres[:, None] + offsets]
        x = torch.as_tensor(stack, device=device, dtype=torch.float32)
        y = model((x - mean) / std)
        output[start:stop] = (y[:, 0] * std + mean).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=Path, help="Original recording for normalization of an excerpt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    movie = np.load(args.movie, mmap_mode="r")
    prefix = np.load(args.prefix, mmap_mode="r") if args.prefix else movie
    if movie.ndim != 3 or len(movie) < 61 or args.batch_size < 1:
        parser.error("Provide at least 61 frames and a positive batch size.")
    if prefix.ndim != 3 or len(prefix) < 100 or prefix.shape[1:] != movie.shape[1:]:
        parser.error("Normalization needs 100 frames with the same spatial crop. Use --prefix for clips.")
    if any(n < 16 or n % 2 for n in movie.shape[1:]):
        parser.error("Both spatial dimensions must be even and at least 16.")
    mean, std = float(prefix[:100].mean()), float(prefix[:100].std())
    if not np.isfinite([mean, std]).all() or std <= 0:
        parser.error("The normalization window needs finite intensities and nonzero variance.")
    if args.output.exists():
        parser.error("Choose a new output path.")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(args.checkpoint).to(args.device)
    shape = (len(movie) - 60, *movie.shape[1:])
    output = np.lib.format.open_memmap(args.output, mode="w+", dtype=np.float32, shape=shape)
    reconstruct(model, movie, output, mean, std, args.batch_size)
    output.flush()


if __name__ == "__main__":
    main()
