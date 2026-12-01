"""Retrain in CUDA and evaluate fresh clean-reference calcium simulations."""
from __future__ import annotations

import numpy as np

from cuda_supplement_common import (
    MovieBatch, OUTPUT, SEEDS, VARIANTS, hardware, image_metrics, initialise,
    predict, train_model, write_csv, write_json,
)
from deepinterpolation_improve.experiments.blind_temporal.simulation import make_movie

SIGNAL_TRAIN = (100, 101, 102)
SIGNAL_VALIDATION = 200
SIGNAL_TEST = range(301, 313)
POISSON_PEAKS = (16, 32)
EPOCHS = 25


def build(seeds):
    return [make_movie(seed, peak) for seed in seeds for peak in POISSON_PEAKS]


def score_events(prediction, movie, condition):
    footprints = movie["footprints"]
    design = np.column_stack((footprints.reshape(len(footprints), -1).T,
                              np.ones(footprints[0].size)))
    projection = np.linalg.pinv(design, rcond=1e-6)
    pred = prediction.reshape(len(prediction), -1) @ projection.T
    truth = movie["clean_traces"].T[2:-2]
    rows = []
    for event in movie["events"]:
        cell, idx = event["cell"], event["frame"] - 2
        pre = slice(idx - 8, idx - 3)
        peak = slice(idx - 2, idx + 3)
        area = slice(idx - 2, idx + 11)
        base_ref, base_pred = np.median(truth[pre, cell]), np.median(pred[pre, cell])
        peak_ref, peak_pred = truth[peak, cell], pred[peak, cell]
        amplitude = float(peak_ref.max() - base_ref)
        if amplitude <= 1e-4:
            continue
        amplitude_pred = float(peak_pred.max() - base_pred)
        area_ref = float((truth[area, cell] - base_ref).sum())
        area_pred = float((pred[area, cell] - base_pred).sum())
        rows.append({**condition, **event, "reference_amplitude": amplitude,
                     "predicted_amplitude": amplitude_pred, "signed_relative_error": (amplitude_pred - amplitude) / amplitude,
                     "peak_shift_frames": int(peak_pred.argmax()) - int(peak_ref.argmax()),
                     "peak_value_change": float(peak_pred.max() - peak_ref.max()),
                     "baseline_change": float(base_pred - base_ref), "reference_area": area_ref,
                     "predicted_area": area_pred, "area_error": area_pred - area_ref})
    return rows, pred[:, :len(footprints)]


def main():
    initialise()
    root = OUTPUT / "simulation"
    training = [movie["noisy"] for movie in build(SIGNAL_TRAIN)]
    validation = [movie["noisy"] for movie in build([SIGNAL_VALIDATION])]
    training_array = np.concatenate(training)
    mean, std = float(training_array.mean()), float(training_array.std())
    training, validation = MovieBatch(training, mean, std), MovieBatch(validation, mean, std)
    write_json(root / "protocol.json", {"hardware": hardware(), "train_signals": SIGNAL_TRAIN,
               "validation_signal": SIGNAL_VALIDATION, "test_signals": list(SIGNAL_TEST), "peaks": POISSON_PEAKS,
               "normalization": [mean, std], "training_seeds": SEEDS, "epochs": EPOCHS})
    # Complete selection before any diagnostic movie is generated.
    models = {(name, seed): train_model(name, seed, training, validation, EPOCHS, root / name / str(seed))
              for name in VARIANTS for seed in SEEDS}
    models.update({("Raw", -1): None, ("TemporalMean", -1): None})
    image_rows, event_rows, traces = [], [], {}
    for signal_seed in SIGNAL_TEST:
        for peak, movie in zip(POISSON_PEAKS, build([signal_seed])):
            signals = {"reference": movie["clean_traces"][:, 2:-2].T}
            for (name, seed), model in models.items():
                condition = {"signal_seed": signal_seed, "poisson_peak": peak, "method": name, "training_seed": seed}
                prediction = movie["noisy"][2:-2] if name == "Raw" else predict(movie["noisy"], mean, std, model)
                image_rows.append({**condition, **image_metrics(prediction, movie["clean"][2:-2], 1.0)})
                events, trace = score_events(prediction, movie, condition)
                event_rows.extend(events)
                signals[f"{name}_{seed}"] = trace
            signals["TMASR_residual_0"] = signals["TMASR_0"] - signals["TemporalMean_-1"]
            traces.update({f"{signal_seed}_{peak}_{key}": value for key, value in signals.items()})
    write_csv(root / "movies.csv", image_rows)
    write_csv(root / "events.csv", event_rows)
    np.savez_compressed(root / "traces.npz", **traces)
    print(f"simulation complete: {len(image_rows)} movie-method rows, {len(event_rows)} event rows", flush=True)


if __name__ == "__main__":
    main()
