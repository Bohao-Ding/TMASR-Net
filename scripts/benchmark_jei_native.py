"""Time frozen native inference paths on the common optical test interval."""
import argparse
import csv
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from cuda_supplement_common import OUTPUT as PRIOR, ROOT, hardware, image_metrics, write_csv, write_json
from cuda_supplement_paired import map_reference, project
from deepinterpolation_improve.experiments.paper_evidence_v1.profiling import inference_copy
from evaluate_native_external import native_prediction
from prepare_spectral_evidence import DATA, OUTPUT, START, STOP
from run_spectral_paired import RECORDS, prefix, read_json, spatial
from run_spectral_windows import architecture

CENTRES = slice(75, 725)
METHODS = ("Folded TMASR (60)", "FAST", "DeepCAD-RT (5 epochs)")
ARTIFACTS = OUTPUT / "jei_native"


def load_model(record, method):
    upstream = ROOT / ".external_methods"
    if method == METHODS[0]:
        path = OUTPUT / "windows" / record / "training/w30/TMASR/0/best.pt"
        model = architecture("TMASR", 30)
    elif method == "FAST":
        sys.path.insert(0, str(upstream / "FAST"))
        from models.Unet_Lite import Unet_Lite

        previous = OUTPUT / "native" if record == "fly_01" else PRIOR / "paired"
        path = previous / record / "FAST/final.pt"
        model = Unet_Lite(4, 4, True, f_maps=[64, 64, 64], num_groups=32).cuda()
    else:
        sys.path.insert(0, str(upstream / "DeepCAD-RT/DeepCAD_RT_pytorch"))
        from deepcad.network import Network_3D_Unet

        path = OUTPUT / "native_notebook" / record / "DeepCAD-RT-notebook/final.pt"
        model = Network_3D_Unet(f_maps=16).cuda().to(memory_format=torch.channels_last_3d)
    model.load_state_dict(torch.load(path, weights_only=True)["model"])
    model.eval()
    if method == METHODS[0]:
        model = inference_copy(model, fold_subpixel=True).to(memory_format=torch.channels_last)
    return model, path


def folded_output(model, movie, mean, std, margin):
    device = torch.from_numpy(movie).cuda()
    device.sub_(mean).div_(std)
    offsets = torch.tensor([*range(-30, 0), *range(1, 31)], device="cuda")
    height, width = movie.shape[1:]
    out = np.empty((650, height - 2 * margin, width - 2 * margin), dtype=np.float32)
    for output_id, index in enumerate(range(CENTRES.start, CENTRES.stop)):
        batch = device.index_select(0, offsets + index)[None].contiguous(memory_format=torch.channels_last)
        estimate = model(batch)[0, 0, margin:-margin, margin:-margin]
        out[output_id] = estimate.cpu().numpy() * std + mean
    return out


def extract_example(movie, roi, centre, yy, xx):
    trace = project(movie[centre - 30:centre + 31], roi[None])[:, 0]
    return movie[centre][yy, xx].copy(), trace


@torch.inference_mode()
def run_record(record, rounds):
    low, high = [np.load(DATA / "paired" / f"{record}_{role}.npy", mmap_mode="r")
                 for role in ("low", "high")]
    movie = np.array(low, dtype=np.float32)
    assert len(movie) == STOP - START == 800
    info, points, margin = spatial(record)
    reference = map_reference(high[CENTRES], info)
    early = prefix(record, "low")
    mean, std = float(early[:100].mean()), float(early[:100].std())
    black = info["low_calibration_p01"]
    scale = info["low_calibration_p99"] - black
    with (OUTPUT / "native" / record / "events.csv").open(newline="") as stream:
        candidates = [(int(row["frame"]), int(row["roi"])) for row in csv.DictReader(stream)
                      if row["method"] == "Raw" and 4905 <= int(row["frame"]) < 5495]
    frame, roi_index = min(candidates, key=lambda item: (abs(item[0] - 5200), item[0], item[1]))
    centre = frame - START - CENTRES.start
    roi = points[roi_index]
    yy = np.clip(np.arange(roi[0] - 25, roi[0] + 26), 0, reference.shape[1] - 1)
    xx = np.clip(np.arange(roi[1] - 25, roi[1] + 26), 0, reference.shape[2] - 1)
    grid = np.ix_(yy, xx)
    panels = {
        "Raw": extract_example(movie[CENTRES, margin:-margin, margin:-margin], roi, centre, *grid),
        "High-signal reference": extract_example(reference, roi, centre, *grid),
    }
    models = {}
    checkpoints = {}
    quality, times = [], []
    for name in METHODS:
        models[name], path = load_model(record, name)
        checkpoints[name] = str(path.relative_to(ROOT))
    fast_dir = ROOT / checkpoints["FAST"]
    fast_mean = read_json(fast_dir.with_name("training.json"))["training_mean"]

    for round_id in range(rounds + 1):
        order = METHODS[round_id % len(METHODS):] + METHODS[:round_id % len(METHODS)]
        for name in order:
            model = models[name]
            forward_events = []

            def start_forward(_model, _args):
                start = torch.cuda.Event(enable_timing=True)
                start.record()
                forward_events.append((start, torch.cuda.Event(enable_timing=True)))

            def end_forward(_model, _args, _result):
                forward_events[-1][1].record()

            pre = model.register_forward_pre_hook(start_forward)
            post = model.register_forward_hook(end_forward)
            torch.cuda.synchronize()
            started = time.perf_counter()
            if name == METHODS[0]:
                result = folded_output(model, movie, mean, std, margin)
            else:
                worker = SimpleNamespace(model=model, method="FAST" if name == "FAST" else "DeepCAD-RT")
                output = native_prediction(worker, movie, record, "test", fast_mean=fast_mean)
                result = np.ascontiguousarray(output[CENTRES, margin:-margin, margin:-margin])
                del output
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            pre.remove()
            post.remove()
            if result.shape != reference.shape or not np.isfinite(result).all():
                raise ValueError(f"{record}: invalid output from {name}")
            forward_ms = sum(s.elapsed_time(e) for s, e in forward_events)
            print(record, round_id, name, round(elapsed, 3), "seconds", flush=True)
            if round_id == 0:
                quality.append(dict(recording=record, method=name, centres=len(result),
                                    **image_metrics(result - black, reference - black, scale)))
                panels[name] = extract_example(result, roi, centre, *grid)
            else:
                times.append(dict(recording=record, method=name, round=round_id,
                                  input_frames=len(movie), output_frames=len(result),
                                  height=movie.shape[1], width=movie.shape[2],
                                  forward_calls=len(forward_events), total_ms=1000 * elapsed,
                                  forward_ms=forward_ms, ms_per_output=1000 * elapsed / len(result),
                                  forward_ms_per_output=forward_ms / len(result)))
            del result

    out = ARTIFACTS / record
    images, traces = [], []
    for method, (panel, trace) in panels.items():
        for y, x in np.ndindex(panel.shape):
            images.append(dict(method=method, x=x, y=y, intensity=panel[y, x]))
        for offset, intensity in enumerate(trace, -30):
            traces.append(dict(method=method, offset=offset, intensity=intensity))
    write_csv(out / "panels.csv", images)
    write_csv(out / "traces.csv", traces)
    write_csv(out / "quality.csv", quality)
    write_csv(out / "timing.csv", times)
    write_json(out / "protocol.json", dict(
        hardware=hardware(), native_source=[START, STOP], common_outputs=[4875, 5525],
        elapsed_boundary="decoded host float32 input to contiguous common host output",
        weight_dtype="float32", execution="eager", cudnn_allow_tf32=True, matmul_allow_tf32=False,
        sync_rounds=rounds, warmup_rounds=1, order=list(METHODS), checkpoint=checkpoints,
        source_frame=frame, roi_index_zero_based=roi_index, roi_yx=roi.tolist(),
        crop_y=yy.tolist(), crop_x=xx.tolist(), intensity_range=[black, black + scale],
        example_rule="reference events with 30 common frames on both sides: nearest to 5200, then earliest frame and lowest ROI index"
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", choices=RECORDS, nargs="+", default=list(RECORDS))
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    for recording in args.recording:
        run_record(recording, args.rounds)
