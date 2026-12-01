"""Compare matched eager and graph inference, including a TIFF processing path."""
from __future__ import annotations

import json
import time

import numpy as np
import tifffile
import torch

from cuda_supplement_common import OFFSETS, hardware, initialise, model_for, write_csv, write_json
from cuda_supplement_paired import RECORDINGS, load_pair
from deepinterpolation_improve.experiments.paper_evidence_v1.profiling import conv_profile
from deepinterpolation_improve.experiments.paper_evidence_v1.models import SubpixelResidualUNet
from prepare_transient_holdout import HOLDOUT
from run_transient_improvement import OUTPUT, PRIOR
from transient_models import NEAREST, InnovationPredictor, load_temporal


class Graph:
    def __init__(self, model, example):
        self.input = example.clone(memory_format=torch.channels_last)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(10):
                model(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = model(self.input)

    def __call__(self, image):
        self.input.copy_(image)
        self.graph.replay()
        return self.output


def readback(call, source, offsets, mean, std):
    started = time.perf_counter()
    ring = {}
    count = 0
    with tifffile.TiffFile(source) as tiff:
        for index, page in enumerate(tiff.pages):
            ring[index] = page.asarray()
            if index < 4:
                continue
            centre = index - 2
            x = np.stack([ring[centre + offset] for offset in offsets]).astype(np.float32)
            x = torch.from_numpy(((x - mean) / std).astype(np.float16))[None]
            output = call(x.cuda().contiguous(memory_format=torch.channels_last))
            _ = output.float().cpu().numpy() * std + mean
            count += 1
            ring.pop(index - 4)
    return count, (time.perf_counter() - started) * 1000 / count


def models(record):
    weights = json.loads((OUTPUT / "paired" / record / "freeze.json").read_text(encoding="utf-8"))["spatial_weights"]
    path = PRIOR / "paired" / record
    previous = path / "TMASR/0/best.pt"
    wide = load_temporal(previous)
    near = SubpixelResidualUNet(2).cuda().to(memory_format=torch.channels_last)
    near_vertical = SubpixelResidualUNet(2).cuda().to(memory_format=torch.channels_last)
    state = torch.load(OUTPUT / "paired" / record / "training/Near/0/best.pt", weights_only=True)["model"]
    near.load_state_dict(state)
    near_vertical.load_state_dict(state)
    full = model_for("FullRes")
    full.load_state_dict(torch.load(path / "FullRes/0/best.pt", weights_only=True)["model"])
    return {
        "FullRes": (full, OFFSETS),
        "Wide": (wide, OFFSETS),
        "Near": (near, NEAREST),
        "Wide+Spatial": (InnovationPredictor(load_temporal(previous), weights["Wide:0"]), (*OFFSETS, 0)),
        "Near+Vertical": (InnovationPredictor(near_vertical, weights["Near+Vertical:0"], vertical_only=True), (*NEAREST, 0)),
        "Wide+OpticalEvent": (InnovationPredictor(load_temporal(previous), weights["Wide+OpticalEvent:0"], vertical_only=True), (*OFFSETS, 0)),
    }


@torch.inference_mode()
def benchmark(record):
    directory = OUTPUT / "timing" / record
    directory.mkdir(parents=True, exist_ok=True)
    source = HOLDOUT / f"{record}_timing.tif"
    frames = np.load(HOLDOUT / f"{record}_low.npy", mmap_mode="r")[:132]
    tifffile.imwrite(source, frames, photometric="minisblack")
    previous_low = load_pair(record, "low")
    mean, std = float(previous_low[:100].mean()), float(previous_low[:100].std())
    group = models(record)
    row_list = []
    captures, buffers, costs, baseline_peaks = {}, {}, {}, {}
    for name, (model, offsets) in group.items():
        profile = conv_profile(model, (len(offsets), *frames.shape[1:]), device="cuda")
        if isinstance(model, InnovationPredictor):
            # The fixed functional convolution has no module hook.
            spatial_outputs = int(np.prod(frames.shape[1:]))
            profile["conv_macs"] += spatial_outputs * model.kernel.numel()
            profile["conv_flops"] = 2 * profile["conv_macs"]
            profile["conv_gflops"] = profile["conv_flops"] / 1e9
            profile["conv_activation_elements"] += spatial_outputs
        costs[name] = profile
        model.half().eval()
        indices = np.arange(2, len(frames)-2)[:, None] + np.array(offsets)[None]
        host = (frames[indices].astype(np.float32) - mean) / std
        tensor = torch.from_numpy(host.astype(np.float16)).cuda().contiguous(memory_format=torch.channels_last)
        buffers[name] = tensor
        for _ in range(25):
            model(tensor[:1])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        model(tensor[:1])
        torch.cuda.synchronize()
        baseline_peaks[name] = (torch.cuda.max_memory_allocated() - before) / 2**20
        graph = Graph(model, tensor[:1])
        other = graph(tensor[1:2])
        ordinary = model(tensor[1:2])
        difference = float((other - ordinary).abs().max())
        captures[name] = (graph, difference)
    for iteration in range(5):
        plan = [(name, kind) for name in group for kind in ("eager", "graph")]
        if iteration % 2:
            plan.reverse()
        for name, kind in plan:
            model, offsets = group[name]
            call = model if kind == "eager" else captures[name][0]
            measures = []
            for item in buffers[name].split(1):
                start = time.perf_counter()
                call(item)
                torch.cuda.synchronize()
                measures.append((time.perf_counter() - start) * 1000)
            count, end_to_end = readback(call, source, offsets, mean, std)
            row_list.append({"recording": record, "method": name, "execution": kind, "round": iteration + 1,
                             **costs[name], "scored_centres": count, "normalized_fp16_graph_max_error": captures[name][1],
                             "forward_p50_ms": float(np.median(measures)), "forward_p95_ms": float(np.quantile(measures, .95)),
                             "tiff_to_cpu_ms": end_to_end, "eager_forward_peak_mib": baseline_peaks[name],
                             "lookahead_frames": max(offsets)})
    write_csv(directory / "timing.csv", row_list)
    print(record, "timed", len(row_list), "rounds", flush=True)


def main():
    initialise()
    write_json(OUTPUT / "timing" / "protocol.json", {"hardware": hardware(), "rounds": 5, "batch": 1,
               "precision": "FP16 channels-last", "paired_tiff_centres": 128,
               "source": "first 132 frames of each new interval, repeated input with warm OS cache",
               "file_time": "TIFF page decode, context assembly, normalization, H2D, model, output D2H; excludes acquisition and file output",
               "cost": "two FLOPs per MAC, including the fixed dense 5x5 spatial correction where used",
               "graph_time": "input copy to preallocated tensor and CUDA graph replay; no graph compilation/capture time"})
    for record in RECORDINGS:
        benchmark(record)


if __name__ == "__main__":
    main()
