"""Train and score the paired public calcium movies on the local CUDA device."""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch

from cuda_supplement_benchmark import run_benchmark
from cuda_supplement_common import (
    BATCH, MovieBatch, OUTPUT, ROOT, SEEDS, VARIANTS, atomic_checkpoint, hardware, image_metrics,
    initialise, predict, seed_run, train_model, write_csv, write_json,
)
from cuda_supplement_paired import (
    FPS, FRAMES, RECORDINGS, TRAIN_END, VAL_END, event_scores, load_pair, prepare_reference, project,
)

EPOCHS = 50
FAST_UPDATES = EPOCHS * math.ceil((TRAIN_END - 4) / BATCH)


def run_fast(low, output, test=None):
    from evaluate_native_external import native_prediction
    from run_native_external import NativeWorker

    sys.path.append(str(ROOT / ".external_methods" / ".venv" / "Lib" / "site-packages"))
    seed_run(0)
    worker = NativeWorker("FAST", output.name, training_movie=np.asarray(low[:TRAIN_END], dtype=np.float32))
    mean = float(worker.frame_means.mean())
    directory = output / "FAST"
    directory.mkdir(exist_ok=True)
    path = directory / "final.pt"
    if path.exists():
        worker.model.load_state_dict(torch.load(path, weights_only=True)["model"])
    else:
        started = time.monotonic()
        for step in range(FAST_UPDATES):
            worker.optim.zero_grad(set_to_none=True)
            loss = worker.loss(step)
            loss.backward()
            worker.optim.step()
            if (step + 1) % 2000 == 0 or step + 1 == FAST_UPDATES:
                print(output.name, "FAST updates", step + 1, float(loss.detach()), flush=True)
        atomic_checkpoint(path, {"model": worker.model.state_dict()})
        write_json(directory / "training.json", {"hardware": hardware(), "seed": 0,
                   "equivalent_native_epochs": FAST_UPDATES / worker.steps_per_epoch,
                   "steps": FAST_UPDATES, "training_mean": mean,
                   "upstream_commit": worker.cfg["commit"],
                   "parameters": sum(weight.numel() for weight in worker.model.parameters()),
                   "seconds": time.monotonic() - started})
    test = np.asarray(low[VAL_END:] if test is None else test, dtype=np.float32)
    return native_prediction(worker, test, output.name, "test", fast_mean=mean)[2:-2]


def run_recording(recording, stage):
    low = load_pair(recording, "low", VAL_END if stage == "train" else FRAMES)
    output = OUTPUT / "paired" / recording
    mean, std = float(low[:100].mean()), float(low[:100].std())
    if stage == "fast":
        high = load_pair(recording, "high")
        score(recording, low, high, mean, std, output, {"FAST": run_fast(low, output)}, stage)
        return
    train, val = MovieBatch([low[:TRAIN_END]], mean, std), MovieBatch([low[TRAIN_END:VAL_END]], mean, std)
    write_json(output / "protocol.json", {"hardware": hardware(), "recording": recording,
               "raw_ranges_half_open": {"training": [0, TRAIN_END], "validation": [TRAIN_END, VAL_END],
                                        "test": [VAL_END, FRAMES]},
               "offsets": [-2, -1, 1, 2], "fps": FPS, "shape": list(low.shape[1:]),
               "low_normalization_first_100_training_frames": [mean, std], "training_seeds": SEEDS,
               "epochs": EPOCHS, "training_target": "noisy centre frame", "source_reference": "synchronized high SNR"})
    models = {(name, seed): train_model(name, seed, train, val, EPOCHS, output / name / str(seed))
              for seed in SEEDS for name in VARIANTS}
    del train, val
    if stage == "train":
        return
    high = load_pair(recording, "high")
    score(recording, low, high, mean, std, output, models, stage)
    run_benchmark({name: models[name, 0] for name in VARIANTS}, low[VAL_END:], mean, std, output)
    print(f"{recording} paired and timing complete", flush=True)


def score(recording, low, high, mean, std, output, models, stage):
    info, points, reference, ref_traces, events = prepare_reference(low, high, output)
    margin = info["score_margin"]
    black = info["low_calibration_p01"]
    scale = info["low_calibration_p99"] - black
    data = low[VAL_END:]
    if stage == "fast":
        predictions = ((name, 0, movie) for name, movie in models.items())
    else:
        predictions = (
            (name, seed, data[2:-2] if name == "Raw" else predict(data, mean, std, model))
            for (name, seed), model in {("Raw", -1): None, ("TemporalMean", -1): None, **models}.items()
        )
    image_rows, event_rows, traces = [], [], {"reference": ref_traces}
    for name, seed, prediction in predictions:
        prediction = prediction[:, margin:-margin, margin:-margin]
        field = {"recording": recording, "method": name, "training_seed": seed}
        image_rows.append({**field, "frames": len(reference),
                           **image_metrics(prediction - black, reference - black, scale)})
        method_traces = project(prediction, points)
        event_rows.extend(event_scores(method_traces, ref_traces, events, field))
        traces[f"{name}_{seed}"] = method_traces
        print(recording, name, seed, image_rows[-1], "reference events", len(events), flush=True)
    tag = "_fast" if stage == "fast" else ""
    write_csv(output / f"images{tag}.csv", image_rows)
    if event_rows:
        write_csv(output / f"events{tag}.csv", event_rows)
    np.savez_compressed(output / f"traces{tag}.npz", **traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", choices=RECORDINGS)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--fast", action="store_true")
    stages.add_argument("--train", action="store_true")
    args = parser.parse_args()
    initialise()
    if args.fast:
        from filelock import FileLock

        folder = OUTPUT / "paired" / args.recording
        with FileLock(str(folder / "fast.log.lock")):
            if not (folder / "traces_fast.npz").exists():
                run_recording(args.recording, "fast")
    else:
        run_recording(args.recording, "train" if args.train else "core")


if __name__ == "__main__":
    main()
