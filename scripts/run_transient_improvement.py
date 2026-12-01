"""Match temporal variants and evaluate spatial innovations on untouched intervals."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from cuda_supplement_common import (
    OFFSETS, OUTPUT as PRIOR, ROOT, SEEDS, MovieBatch, hardware, image_metrics,
    initialise, model_for, predict, train_model, write_csv, write_json,
)
from cuda_supplement_paired import (
    RECORDINGS, TRAIN_END, VAL_END, calibrate, event_scores, fixed_rois,
    load_pair, map_reference, project, reference_events,
)
from prepare_transient_holdout import HOLDOUT, START, STOP
from transient_models import NEAREST, fit_innovation, correct, load_temporal, train_variant
from transient_optical_calibration import fit_followup, prepare_reference_fit

OUTPUT = ROOT / "artifacts" / "transient_improvement_20261127"
MODEL_NAMES = ("Near", "NoAnchor")
EPOCHS = 50


def train_or_load(record, low):
    directory = OUTPUT / "paired" / record
    mean, std = float(low[:100].mean()), float(low[:100].std())
    models = {}
    for seed in SEEDS:
        models["Wide", seed] = load_temporal(PRIOR / "paired" / record / "TMASR" / str(seed) / "best.pt")
        for model in MODEL_NAMES:
            models[model, seed] = train_variant(
                model, seed, [low[:TRAIN_END]], [low[TRAIN_END:VAL_END]], mean, std, EPOCHS,
                directory / "training" / model / str(seed),
            )
    return mean, std, models


def offsets_for(name):
    return NEAREST if name == "Near" else OFFSETS


def fit_weights(low, mean, std, models, reference_fit):
    # The original scoring interval is now development data.
    fitted = {}
    fit_block = low[1200:1500]
    for (name, seed), model in models.items():
        if name == "NoAnchor":
            continue
        base = predict(fit_block, mean, std, model, offsets_for(name))
        fitted[f"{name}:{seed}"] = fit_innovation(fit_block[2:-2], base, std)
        if name in ("Wide", "Near"):
            for label, value in fit_followup(fit_block[2:-2], base, std, name, reference_fit).items():
                fitted[f"{label}:{seed}"] = value
    return fitted


def optics(record, low, high):
    fit_low, fit_high = low[TRAIN_END:VAL_END], high[TRAIN_END:VAL_END]
    calibration = calibrate(fit_low, fit_high)
    calibrated = map_reference(fit_high, calibration)
    points = fixed_rois(calibrated)
    write_json(OUTPUT / "paired" / record / "calibration.json",
               {**calibration, "roi_centres_yx": points.tolist()})
    return calibration, points, project(calibrated, points)


def centred_metrics(estimate, base, observed, reference, scale):
    shape = reference.shape
    sample = 0.0
    for start in range(0, len(reference), 16):
        chunk = slice(start, start + 16)
        delta = estimate[chunk] - base[chunk]
        noise = observed[chunk] - reference[chunk]
        sample += float((delta * noise).sum(dtype=np.float64))
    return -2 * sample / np.prod(shape) / (scale**2)


def residual_correlations(noisy, mapped):
    # The low–high discrepancy mixes residual detector noise and alignment/calibration error.
    resid = noisy.astype(np.float32) - mapped
    resid -= resid.mean(axis=0, dtype=np.float64).astype(np.float32)
    variance = float(np.mean(resid**2, dtype=np.float64))
    return {label: float(np.mean(a*b, dtype=np.float64) / variance) for label, a, b in [
        ("x1", resid[:, :, 1:], resid[:, :, :-1]), ("y1", resid[:, 1:], resid[:, :-1]),
        ("x2", resid[:, :, 2:], resid[:, :, :-2]), ("y2", resid[:, 2:], resid[:, :-2]),
        ("t1", resid[1:], resid[:-1]),
    ]}


def score(record, stage, low, high, start, mean, std, models, weights, spatial_calibration, fast=None):
    info, points, cal_traces = spatial_calibration
    margin = info["score_margin"]
    black = info["low_calibration_p01"]
    scale = info["low_calibration_p99"] - black
    reference = map_reference(high[2:-2], info)
    ref_traces = project(reference, points)
    events = list(reference_events(ref_traces, cal_traces))
    raw_full = low[2:-2]
    raw_crop = raw_full[:, margin:-margin, margin:-margin].astype(np.float32)
    image_rows, event_rows, traces = [], [], {"reference": ref_traces}
    raw_projected = project(raw_crop, points)

    def evaluate_traces(projected, field):
        rows = event_scores(projected, ref_traces, events, field, frame_start=start + 2)
        for item, (roi, index, common_f0) in zip(rows, events):
            baseline = np.median(projected[index-28:index-8, roi])
            value = (projected[index, roi] - baseline) / common_f0
            amp = item["reference_peak_dff"]
            item["fixed_reference_time_relative_error"] = float((value - amp) / amp)
        event_rows.extend(rows)
        traces[f"{field['method']}_{field['training_seed']}"] = projected

    def evaluate(name, seed, restored, base=None):
        restored = restored[:, margin:-margin, margin:-margin]
        field = {"recording": record, "method": name, "training_seed": seed, "frames": len(reference)}
        metrics = image_metrics(restored - black, reference - black, scale)
        mismatch = 0.0 if base is None else centred_metrics(
            restored, base[:, margin:-margin, margin:-margin], raw_crop, reference, scale
        )
        image_rows.append({**field, **metrics, "noisy_minus_reference_delta_nmse": mismatch})
        projected = project(restored, points)
        evaluate_traces(projected, field)
        if name == "Wide":
            for readout in ("Wide+ROIIndependent", "Wide+ROIOptical"):
                if f"{readout}:{seed}" in weights:
                    gain, = weights[f"{readout}:{seed}"]
                    estimate = projected + gain * (raw_projected - projected)
                    evaluate_traces(estimate, {**field, "method": readout})

    evaluate("Raw", -1, raw_full)
    evaluate("MeanWide", -1, predict(low, mean, std))
    evaluate("MeanNear", -1, predict(low, mean, std, offsets=NEAREST))
    if fast is not None:
        evaluate("FAST", 0, fast)
    for (name, seed), model in models.items():
        base = predict(low, mean, std, model, offsets_for(name))
        evaluate(name, seed, base)
        if (fitted := weights.get(f"{name}:{seed}")) is not None:
            evaluate(f"{name}+Spatial", seed, correct(raw_full, base, fitted), base)
            if name == "Wide":
                evaluate("Wide+RawMix", seed, correct(raw_full, base, fitted, full_frame=True), base)
            for adjustment in ("Vertical", "OpticalMSE", "OpticalEvent"):
                variant = f"{name}+{adjustment}"
                if f"{variant}:{seed}" in weights:
                    parameters = weights[f"{variant}:{seed}"]
                    evaluate(variant, seed, correct(raw_full, base, parameters, vertical_only=True), base)
    root = OUTPUT / "paired" / record / stage
    write_csv(root / "images.csv", image_rows)
    write_csv(root / "events.csv", event_rows)
    write_json(root / "metadata.json", {"source_frames_half_open": [start, start + len(low)],
               "scored_centres": len(reference), "reference_events": len(events),
               "low_high_discrepancy_autocorrelation": residual_correlations(raw_crop, reference)})
    np.savez_compressed(root / "traces.npz", **traces)
    print(record, stage, len(reference), "frames,", len(events), "events", flush=True)


def run_record(record, stage):
    low = load_pair(record, "low")
    mean, std, models = train_or_load(record, low)
    if stage == "train":
        return
    directory = OUTPUT / "paired" / record
    freeze = directory / "freeze.json"
    high = load_pair(record, "high")
    optics_info = optics(record, low, high)
    if stage == "dev":
        reference_fit = prepare_reference_fit(high[1200:1500], optics_info)
        weights = fit_weights(low, mean, std, models, reference_fit)
        write_json(freeze, {"hardware": hardware(), "spatial_weights": weights,
                   "training": [0, 900], "checkpoint_selection": [900, 1200],
                   "noise_only_and_optical_calibration": [1200, 1500], "development_scoring": [1500, 1800],
                   "optical_calibration_events": len(reference_fit[2]),
                   "unopened_holdout": [START, STOP], "training_seeds": SEEDS})
    else:
        weights = json.loads(freeze.read_text(encoding="utf-8"))["spatial_weights"]
    if stage == "dev":
        score(record, stage, low[1500:1800], high[1500:1800], 1500,
              mean, std, models, weights, optics_info)
    else:
        later_low, later_high = (np.load(HOLDOUT / f"{record}_{role}.npy", mmap_mode="r")
                                 for role in ("low", "high"))
        from run_cuda_supplement_paired import run_fast

        previous = PRIOR / "paired" / record
        for seed in SEEDS:
            full = model_for("FullRes")
            full.load_state_dict(torch.load(previous / "FullRes" / str(seed) / "best.pt", weights_only=True)["model"])
            models["FullRes", seed] = full.eval()
        fast = run_fast(low, previous, later_low)
        score(record, stage, later_low, later_high, START, mean, std, models, weights, optics_info, fast=fast)


def run_fly():
    record = "fly_01"
    directory = OUTPUT / "paired" / record
    low = np.load(HOLDOUT / f"{record}_low.npy", mmap_mode="r")
    mean, std = float(low[:100].mean()), float(low[:100].std())
    train = MovieBatch([low[:TRAIN_END]], mean, std)
    val = MovieBatch([low[TRAIN_END:VAL_END]], mean, std)
    models = {}
    for seed in SEEDS:
        models["Wide", seed] = train_model("TMASR", seed, train, val, EPOCHS,
                                         directory / "training" / "Wide" / str(seed))
        models["FullRes", seed] = train_model("FullRes", seed, train, val, EPOCHS,
                                            directory / "training" / "FullRes" / str(seed))
        models["Near", seed] = train_variant("Near", seed, [low[:TRAIN_END]],
                     [low[TRAIN_END:VAL_END]], mean, std, EPOCHS, directory / "training" / "Near" / str(seed))
    del train, val
    high = np.load(HOLDOUT / f"{record}_high.npy", mmap_mode="r")
    optics_info = optics(record, low, high)
    reference_fit = prepare_reference_fit(high[1200:1500], optics_info)
    weights = fit_weights(low, mean, std, models, reference_fit)
    source = OUTPUT / "paired" / "zebrafish_01"
    zebrafish_weights = json.loads((source / "freeze.json").read_text(encoding="utf-8"))["spatial_weights"]
    for seed in SEEDS:
        models["TransferWide", seed] = load_temporal(PRIOR / "paired" / "zebrafish_01" / "TMASR" / str(seed) / "best.pt")
        weights[f"TransferWide:{seed}"] = zebrafish_weights[f"Wide:{seed}"]
    write_json(directory / "freeze.json", {"hardware": hardware(), "source_doi": "10.5281/zenodo.6296555",
               "training": [0, TRAIN_END], "checkpoint_selection": [TRAIN_END, VAL_END],
               "noise_only_and_optical_calibration": [1200, 1500], "test": [1500, len(low)],
               "optical_calibration_events": len(reference_fit[2]),
               "training_seeds": SEEDS, "spatial_weights": weights,
               "transfer": "zebrafish temporal and spatial coefficients, normalized using first 100 fly low-SNR frames"})
    score(record, "holdout", low[1500:], high[1500:], 1500, mean, std, models, weights, optics_info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "dev", "holdout", "fly"))
    parser.add_argument("--record", choices=RECORDINGS)
    args = parser.parse_args()
    initialise()
    if args.stage == "fly":
        run_fly()
        return
    for record in (args.record,) if args.record else RECORDINGS:
        run_record(record, args.stage)


if __name__ == "__main__":
    main()
