"""Test the unchanged spatial innovation rule on non-overlapping film intervals."""
import json

import numpy as np
import torch

from cuda_supplement_common import SEEDS, hardware, image_metrics, initialise, model_for, predict, write_csv, write_json
from run_cuda_supplement_video import NOISE_SD, add_noise, extract, increment_rmse
from run_transient_improvement import OUTPUT, PRIOR
from transient_models import correct, fit_innovation, load_temporal


def check_intervals(new, previous):
    for left in new:
        a, b = left["first_frame"], left["first_frame"] + left["frames"]
        for right in previous:
            c, d = right["first_frame"], right["first_frame"] + right["frames"]
            if left["film"] == right["film"] and max(a, c) < min(b, d):
                raise ValueError(f"Overlapping film clips: {left['clip']} and {right['clip']}")


def main():
    initialise()
    prior = PRIOR / "video"
    root = OUTPUT / "video"
    spec = json.loads((prior / "protocol.json").read_text(encoding="utf-8"))
    mean, std = spec["normalization_from_noisy_training_clips_only"]
    calibration = extract("Sintel", (.47, .57), 4, "calibration")
    check_intervals([info for info, _ in calibration], spec["training_and_validation_clips"])
    bases = {}
    for seed in SEEDS:
        bases["Wide", seed] = load_temporal(prior / "TMASR" / str(seed) / "best.pt")
        full = model_for("FullRes")
        full.load_state_dict(torch.load(prior / "FullRes" / str(seed) / "best.pt", weights_only=True)["model"])
        bases["FullRes", seed] = full.eval()
    weights = {}
    rng = np.random.default_rng(15221)
    for sd in NOISE_SD:
        clips = [add_noise(movie, sd, rng) for _, movie in calibration]
        for seed in SEEDS:
            estimate = np.concatenate([predict(clip, mean, std, bases["Wide", seed]) for clip in clips])
            weights[sd, seed] = fit_innovation(np.concatenate([clip[2:-2] for clip in clips]), estimate, std)
    bounds = (.615, .84)
    write_json(root / "freeze.json", {"hardware": hardware(), "calibration": [info for info, _ in calibration],
               "test_fractions": bounds, "candidate_density": 20, "spatial_weights": {
                   f"{sd*255:.0f}:{seed}": w for (sd, seed), w in weights.items()}})
    test = [item for film in ("TearsOfSteel", "BigBuckBunny")
            for item in extract(film, bounds, 5, "test", candidate_density=20)]
    check_intervals([info for info, _ in test], json.loads((prior / "held_out_clips.json").read_text(encoding="utf-8")))
    rng = np.random.default_rng(15222)
    rows = []
    for info, reference in test:
        target = reference[2:-2]
        for sd in NOISE_SD:
            noisy = add_noise(reference, sd, rng)
            raw = noisy[2:-2]

            def measure(name, seed, output):
                rows.append({**info, "method": name, "seed": seed, "noise_sigma_8bit": round(sd*255),
                             **image_metrics(output, target, 1.0), "temporal_increment_rmse": increment_rmse(output, target)})

            measure("Raw", -1, raw)
            measure("MeanWide", -1, predict(noisy, mean, std))
            for (name, seed), model in bases.items():
                estimate = predict(noisy, mean, std, model)
                measure(name, seed, estimate)
                if name == "Wide":
                    measure("Wide+Spatial", seed, correct(raw, estimate, weights[sd, seed]))
    write_json(root / "test_clips.json", [info for info, _ in test])
    write_csv(root / "images.csv", rows)
    print("video", len(rows), "clip-condition scores", flush=True)


if __name__ == "__main__":
    main()
