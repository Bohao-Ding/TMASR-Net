"""Matched batch-one CUDA timing on the same TIFF frames and models."""
from __future__ import annotations

import time

import numpy as np
import tifffile
import torch

from cuda_supplement_common import OFFSETS, hardware, write_csv, write_json
from deepinterpolation_improve.experiments.paper_evidence_v1.profiling import conv_profile


def summarize(values):
    return float(np.median(values)), float(np.quantile(values, .95))


@torch.inference_mode()
def run_benchmark(models, noisy, mean, std, output):
    frames = noisy[:132]
    tiff = output / "benchmark_source.tif"
    tifffile.imwrite(tiff, frames, photometric="minisblack")
    height, width = frames.shape[1:]
    costs = {name: conv_profile(model, (4, height, width), device="cuda") for name, model in models.items()}
    for model in models.values():
        model.half().eval()
    indices = np.arange(2, len(frames) - 2)
    offsets = np.array(OFFSETS)
    resident = torch.from_numpy(((frames[indices[:, None] + offsets].astype(np.float32) - mean) / std)
                                .astype(np.float16)).cuda().contiguous(memory_format=torch.channels_last)
    rows = []
    for repeat in range(6):
        names = list(models) if repeat % 2 == 0 else list(reversed(models))
        for name in names:
            model = models[name]
            for index in range(30):
                model(resident[index:index+1])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            forward = []
            for frame in resident.split(1):
                start = time.perf_counter()
                prediction = model(frame)
                torch.cuda.synchronize()
                forward.append(1000 * (time.perf_counter() - start))
                del prediction
            peak = (torch.cuda.max_memory_allocated() - allocated) / 2**20
            started = time.perf_counter()
            stream_output = []
            with tifffile.TiffFile(tiff) as reader:
                ring = {}
                for index, page in enumerate(reader.pages):
                    ring[index] = page.asarray()
                    if index < 4:
                        continue
                    inputs = np.stack([ring[index - 2 + offset] for offset in OFFSETS]).astype(np.float32)
                    inputs = torch.from_numpy(((inputs - mean) / std).astype(np.float16))[None]
                    prediction = model(inputs.cuda().contiguous(memory_format=torch.channels_last))
                    stream_output.append(prediction.float().cpu().numpy()[0, 0] * std + mean)
                    ring.pop(index - 4)
            elapsed = time.perf_counter() - started
            p50, p95 = summarize(forward)
            rows.append({"method": name, "round": repeat + 1, **costs[name],
                         "forward_p50_ms": p50, "forward_p95_ms": p95,
                         "forward_incremental_peak_mib": peak,
                         "tiff_to_cpu_ms_per_frame": elapsed * 1000 / len(stream_output),
                         "frames": len(stream_output)})
    for model in models.values():
        model.float()
    write_csv(output / "timing.csv", rows)
    write_json(output / "timing_protocol.json", {"hardware": hardware(), "shape": [height, width],
               "precision": "FP16", "layout": "channels_last", "batch": 1,
               "protocol": "GPU resident synchronized wall time; ordered TIFF page read with rolling buffer, host normalization, GPU forward, float CPU output. No write-out or acquisition latency.",
               "cache": "same short source TIFF repeatedly opened; OS cache not flushed; alternating method order"})
