"""Shared CUDA training and scoring for the supplementary experiments."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepinterpolation_improve.experiments.blind_temporal.training import atomic_checkpoint, seed_run
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant

OUTPUT = ROOT / "artifacts" / "cuda_supplement_20261127"
DATA = ROOT / "paper_data" / "cuda_supplement_20261127"
VARIANTS = {
    "TMASR": "paper_subpixel_b8d3_mse",
    "FullRes": "paper_fullres_b8d3_mse",
}
OFFSETS = (-2, -1, 1, 2)
SEEDS = (0, 1, 2)
BATCH = 4


def initialise():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    OUTPUT.mkdir(parents=True, exist_ok=True)


def hardware():
    return {
        "gpu": torch.cuda.get_device_name(),
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows, *, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if fieldnames is None else fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


class MovieBatch:
    """GPU-resident noisy frames with windows purged separately for every clip."""

    def __init__(self, clips, mean, std, offsets=OFFSETS):
        arrays = [np.asarray(clip, dtype=np.float32) for clip in clips]
        self.frames = torch.as_tensor(np.concatenate(arrays), device="cuda")
        self.frames.sub_(mean).div_(std)
        starts = np.cumsum([0, *(len(clip) for clip in arrays)])
        centres = np.concatenate([np.arange(lo + 2, hi - 2) for lo, hi in zip(starts[:-1], starts[1:])])
        self.centres = torch.as_tensor(centres, device="cuda")
        self.offsets = torch.tensor(offsets, device="cuda")

    def windows(self, centres):
        return self.frames[centres[:, None] + self.offsets].contiguous(memory_format=torch.channels_last)

    def batches(self, shuffle=False):
        centres = self.centres
        if shuffle:
            centres = centres[torch.randperm(len(centres), device="cuda")]
        for chunk in centres.split(BATCH):
            yield self.windows(chunk), self.frames[chunk, None]


def model_for(name):
    model = create_variant(VARIANTS[name], 4).cuda().to(memory_format=torch.channels_last)
    return model


def train_model(name, seed, training, validation, epochs, directory, *, factory=None):
    seed_run(seed)
    model = model_for(name) if factory is None else factory()
    receipt = directory / "training.json"
    best_path = directory / "best.pt"
    if receipt.exists():
        model.load_state_dict(torch.load(best_path, weights_only=True)["model"])
        return model.eval()
    directory.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, max(1, epochs // 3), gamma=0.5)
    scaler = torch.amp.GradScaler("cuda")
    best, best_epoch = float("inf"), 0
    history = []
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = torch.zeros((), device="cuda")
        for inputs, target in training.batches(shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(inputs)
            loss = torch.nn.functional.mse_loss(prediction.float(), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.detach() * len(target)
        model.eval()
        with torch.inference_mode():
            val_loss = sum((model(inputs) - target).square().mean() * len(target)
                           for inputs, target in validation.batches())
            val_mse = float(val_loss) / len(validation.centres)
        train_mse = float(train_loss) / len(training.centres)
        if not np.isfinite([val_mse, train_mse]).all():
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {directory}")
        if val_mse < best:
            best, best_epoch = val_mse, epoch
            atomic_checkpoint(best_path, {"model": model.state_dict(), "epoch": epoch})
        history.append({"epoch": epoch, "train_mse": train_mse, "validation_mse": val_mse})
        scheduler.step()
        if epoch in (1, epochs) or epoch % 10 == 0:
            print(directory.relative_to(ROOT), epoch, f"val MSE {val_mse:.6f}", flush=True)
    write_csv(directory / "loss.csv", history)
    write_json(receipt, {"model": name, "seed": seed, "epochs": epochs, "best_epoch": best_epoch,
                         "best_val_mse": best, "seconds": time.monotonic() - start,
                         "training_centres": len(training.centres), "validation_centres": len(validation.centres),
                         "hardware": hardware()})
    model.load_state_dict(torch.load(best_path, weights_only=True)["model"])
    return model.eval()


@torch.inference_mode()
def predict(noisy, mean, std, model=None, offsets=OFFSETS):
    batch = MovieBatch([noisy], mean, std, offsets)
    outputs = []
    for windows, _ in batch.batches():
        result = windows.mean(dim=1) if model is None else model(windows)[:, 0]
        outputs.append((result.float() * std + mean).cpu().numpy())
    return np.concatenate(outputs)


@torch.inference_mode()
def image_metrics(prediction, reference, scale):
    from torch.nn.functional import conv2d

    axis = torch.arange(-5, 6, dtype=torch.float32, device="cuda")
    kernel = torch.softmax(-axis.square() / (2 * 1.5**2), dim=0)

    def smooth(values):
        return conv2d(conv2d(values, kernel.view(1, 1, 11, 1)), kernel.view(1, 1, 1, 11))

    mse, similarity = [], []
    for start in range(0, len(reference), 16):
        stop = start + 16
        p = torch.as_tensor(prediction[start:stop], dtype=torch.float32, device="cuda")[:, None]
        y = torch.as_tensor(reference[start:stop], dtype=torch.float32, device="cuda")[:, None]
        mse.extend((p - y).square().mean((1, 2, 3)).cpu().tolist())
        p, y = p / scale, y / scale
        mp, my = smooth(p), smooth(y)
        vp = (smooth(p.square()) - mp.square()).clamp_min(0)
        vy = (smooth(y.square()) - my.square()).clamp_min(0)
        cov = smooth(p * y) - mp * my
        ssim = ((2 * mp * my + .01**2) * (2 * cov + .03**2) /
                ((mp.square() + my.square() + .01**2) * (vp + vy + .03**2)))
        similarity.extend(ssim.mean((1, 2, 3)).cpu().tolist())
    mse = np.asarray(mse, dtype=np.float64)
    return {"psnr_db": float(np.mean(10 * np.log10(scale**2 / np.maximum(mse, 1e-20)))),
            "rmse": float(np.sqrt(mse.mean())), "ssim": float(np.mean(similarity))}
