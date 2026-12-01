"""Fresh clean-reference simulations and a single-frame intervention."""
from __future__ import annotations

import numpy as np

from cuda_supplement_common import OFFSETS, SEEDS, hardware, image_metrics, initialise, predict, write_csv, write_json
from deepinterpolation_improve.experiments.blind_temporal.simulation import make_movie
from run_cuda_supplement_simulation import score_events
from run_transient_improvement import OUTPUT, PRIOR, offsets_for
from transient_models import NEAREST, correct, fit_innovation, load_temporal, train_variant

TRAIN = (100, 101, 102)
VALIDATION = (200,)
CALIBRATION = tuple(range(401, 407))
TEST = tuple(range(421, 437))
PEAKS = (16, 32)
CONDITIONS = ("independent", "row_noise")


def movies(signals, condition="independent"):
    for signal in signals:
        for peak in PEAKS:
            movie = make_movie(signal, peak)
            if condition == "row_noise":
                rng = np.random.default_rng(91300 + signal + 1000 * peak)
                row_noise = rng.normal(0, .045, size=(*movie["noisy"].shape[:2], 1)).astype(np.float32)
                movie["noisy"] += row_noise
            yield signal, peak, movie


def fit_models(training, validation, mean, std, directory):
    models = {}
    for seed in SEEDS:
        models["Wide", seed] = load_temporal(PRIOR / "simulation" / "TMASR" / str(seed) / "best.pt")
        for name in ("Near", "NoAnchor"):
            models[name, seed] = train_variant(name, seed, training, validation, mean, std, 25,
                                               directory / "training" / name / str(seed))
    return models


def fit_weights(models, mean, std):
    fitted = {}
    for condition in CONDITIONS:
        noisy_movies = [movie["noisy"] for _, _, movie in movies(CALIBRATION, condition)]
        for (name, model_seed), model in models.items():
            if name == "NoAnchor":
                continue
            base = [predict(noisy, mean, std, model, offsets_for(name)) for noisy in noisy_movies]
            weights = fit_innovation(
                np.concatenate([noisy[2:-2] for noisy in noisy_movies]), np.concatenate(base), std,
            )
            fitted[condition, name, model_seed] = weights
    return fitted


def intervention(noisy, model, weights, name, seed, mean, std):
    index = 128
    y, x = np.mgrid[-32:32, -32:32]
    rows = []
    original_window = noisy[index-2:index+3]
    original = predict(original_window, mean, std, model, offsets_for(name))
    # Change only the current frame; all neighbouring frames are bit-for-bit unchanged.
    for width in (0.6, 1.5, 3.0, 5.0):
        spot = (np.exp(-(x*x + y*y) / (2 * width**2)) * 0.2).astype(np.float32)
        window = original_window.copy()
        window[2] += spot
        temporal = predict(window, mean, std, model, offsets_for(name))
        noise = noisy[index:index+1]
        denominator = float(np.sum(spot * spot))
        layers = {"temporal": temporal - original}
        if weights is not None:
            layers["spatial"] = correct(window[2:3], temporal, weights) - correct(noise, original, weights)
        for layer, difference in layers.items():
            rows.append({"model": name, "seed": seed, "condition": layer, "spot_sigma_px": width,
                         "gain": float(np.sum(difference[0] * spot) / denominator)})
    return rows


def main():
    initialise()
    root = OUTPUT / "simulation"
    training = [movie["noisy"] for _, _, movie in movies(TRAIN)]
    validation = [movie["noisy"] for _, _, movie in movies(VALIDATION)]
    all_train = np.concatenate(training)
    mean, std = float(all_train.mean()), float(all_train.std())
    models = fit_models(training, validation, mean, std, root)
    weights = fit_weights(models, mean, std)
    write_json(root / "freeze.json", {"hardware": hardware(), "train": TRAIN, "validation": VALIDATION,
               "calibration": CALIBRATION, "untouched_test": TEST, "poisson_peaks": PEAKS,
               "added_row_noise_std": .045, "spatial_weights": {
                   f"{condition}:{name}:{seed}": value for (condition, name, seed), value in weights.items()},
               "intervention": "fixed 0.2-amplitude Gaussian spot added to the noisy current frame only"})
    image_rows, event_rows, impulse_rows = [], [], []
    for condition in CONDITIONS:
        for signal, peak, movie in movies(TEST, condition):
            raw = movie["noisy"][2:-2]
            clean = movie["clean"][2:-2]

            def evaluate(name, seed, estimate, previous=None):
                info = {"signal_seed": signal, "condition": condition, "poisson_peak": peak,
                        "method": name, "training_seed": seed}
                mismatch = 0.0 if previous is None else -2 * float(np.mean((estimate - previous) * (raw - clean)))
                image_rows.append({**info, **image_metrics(estimate, clean, 1.0),
                                   "noisy_minus_reference_delta_nmse": mismatch})
                measured, _ = score_events(estimate, movie, info)
                event_rows.extend(measured)

            evaluate("Raw", -1, raw)
            evaluate("MeanWide", -1, predict(movie["noisy"], mean, std))
            evaluate("MeanNear", -1, predict(movie["noisy"], mean, std, offsets=NEAREST))
            for (name, seed), model in models.items():
                base = predict(movie["noisy"], mean, std, model, offsets_for(name))
                evaluate(name, seed, base)
                w = weights.get((condition, name, seed))
                if w is not None:
                    evaluate(f"{name}+Spatial", seed, correct(raw, base, w), base)
                    if name == "Wide":
                        evaluate("Wide+RawMix", seed, correct(raw, base, w, full_frame=True), base)
                if condition == "independent" and signal == TEST[0] and peak == 32:
                    impulse_rows.extend(intervention(movie["noisy"], model, w, name, seed, mean, std))
    write_csv(root / "images.csv", image_rows)
    write_csv(root / "events.csv", event_rows)
    write_csv(root / "impulse.csv", impulse_rows)
    print("simulation", len(image_rows), "tests,", len(event_rows), "event scores", flush=True)


if __name__ == "__main__":
    main()
