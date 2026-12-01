"""Cross-film grayscale video denoising with independent added read noise."""
from __future__ import annotations

from zipfile import ZipFile
import shutil

import cv2
import numpy as np

from cuda_supplement_common import (
    DATA, MovieBatch, OUTPUT, SEEDS, VARIANTS, hardware, image_metrics, initialise,
    predict, train_model, write_csv, write_json,
)

FILMS = {
    "Sintel": "sintel-1024-surround.mp4",
    "TearsOfSteel": "tears_of_steel_720p.mov",
    "BigBuckBunny": "big_buck_bunny_720p_stereo.ogg.zip",
}
FPS_CLIP_FRAMES = 96
NOISE_SD = (15 / 255, 30 / 255)
EPOCHS = 35


def video_path(archive):
    path = DATA / archive
    if path.suffix != ".zip":
        return path
    destination = path.with_suffix("")
    if not destination.exists():
        with ZipFile(path) as zipped:
            source, = [item for item in zipped.namelist()
                       if item.lower().endswith((".mkv", ".ogg", ".mov")) and not item.startswith("__MACOSX/")]
            temporary = destination.with_suffix(".tmp")
            with zipped.open(source) as incoming, temporary.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=4 * 1024**2)
            temporary.replace(destination)
    return destination


def extract(film, bounds, count, partition, *, candidate_density=5, excluded=()):
    capture = cv2.VideoCapture(str(video_path(FILMS[film])))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {film}")
    rate = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    clips = []
    for start in np.linspace(int(bounds[0] * total), int(bounds[1] * total) - FPS_CLIP_FRAMES,
                             num=count * candidate_density, dtype=int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        actual_start = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
        if clips and actual_start < clips[-1][0]["first_frame"] + FPS_CLIP_FRAMES:
            continue
        if any(actual_start < end and begin < actual_start + FPS_CLIP_FRAMES for begin,end in excluded):
            continue
        frames, thumbnails = [], []
        for _ in range(FPS_CLIP_FRAMES):
            okay, colour = capture.read()
            if not okay:
                break
            gray = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
            height, width = gray.shape
            y, x = (height - 256) // 2, (width - 256) // 2
            frames.append(gray[y:y+256, x:x+256])
            thumbnails.append(cv2.resize(gray, (64, 40), interpolation=cv2.INTER_AREA))
        if len(frames) < FPS_CLIP_FRAMES:
            continue
        movie = np.stack(frames).astype(np.float32) / 255
        changes = np.abs(np.diff(np.stack(thumbnails).astype(np.float32), axis=0)).mean(axis=(1, 2)) / 255
        if changes.max() > 0.12 or not .05 < movie.mean() < .95 or movie.std() < .045:
            continue
        motion = np.abs(np.diff(movie, axis=0)).mean()
        clips.append(({"film": film, "clip": f"{film}_{actual_start}", "first_frame": actual_start,
                       "frames": len(movie), "fps": rate, "partition": partition,
                       "mean_abs_luma_increment": float(motion)}, movie))
        if len(clips) == count:
            break
    capture.release()
    if len(clips) < count:
        raise RuntimeError(f"{film} {partition}: extracted {len(clips)} of {count} requested shot-like clips")
    return clips


def add_noise(reference, sd, generator):
    return reference + generator.standard_normal(reference.shape, dtype=np.float32) * np.float32(sd)


def increment_rmse(prediction, target):
    # Magnitude in decoded 0–1 luma units per frame, without motion compensation.
    import torch
    p = torch.as_tensor(prediction, dtype=torch.float32, device="cuda")
    y = torch.as_tensor(target, dtype=torch.float32, device="cuda")
    return float((p.diff(dim=0) - y.diff(dim=0)).square().mean().sqrt())


def main():
    initialise()
    root = OUTPUT / "video"
    train_clips = extract("Sintel", (.15, .61), 8, "training")
    val_clips = extract("Sintel", (.63, .81), 3, "validation")
    train_rng, val_rng = np.random.default_rng(12001), np.random.default_rng(12002)
    train_noisy = [add_noise(movie, NOISE_SD[index % 2], train_rng)
                   for index, (_, movie) in enumerate(train_clips)]
    val_noisy = [add_noise(movie, NOISE_SD[index % 2], val_rng)
                 for index, (_, movie) in enumerate(val_clips)]
    all_train = np.concatenate(train_noisy)
    mean, std = float(all_train.mean()), float(all_train.std())
    train, val = MovieBatch(train_noisy, mean, std), MovieBatch(val_noisy, mean, std)
    write_json(root / "protocol.json", {"hardware": hardware(), "training_and_validation_clips":
               [info for info, _ in train_clips + val_clips], "held_out_films": list(FILMS)[1:],
               "test_start_end_fractions": [.15, .78], "test_clips_per_film": 8,
               "deterministic_selection": "first eligible equally spaced nonoverlapping clips, exclude large thumbnail changes and near-uniform/blank clips; centre crop grayscale",
               "decoded_reference_not_raw_sensor_ground_truth": True, "added_noise_unclipped_gaussian_8bit_sigma": [15, 30],
               "normalization_from_noisy_training_clips_only": [mean, std],
               "epochs": EPOCHS, "training_seeds": SEEDS})
    models = {(name, seed): train_model(name, seed, train, val, EPOCHS, root / name / str(seed))
              for name in VARIANTS for seed in SEEDS}
    models.update({("Raw", -1): None, ("TemporalMean", -1): None})
    del train, val
    test = [clip for film in list(FILMS)[1:] for clip in extract(film, (.15, .78), 8, "test")]
    test_rng = np.random.default_rng(12003)
    rows = []
    for info, reference in test:
        target = reference[2:-2]
        for sd in NOISE_SD:
            noisy = add_noise(reference, sd, test_rng)
            for (name, seed), model in models.items():
                prediction = noisy[2:-2] if name == "Raw" else predict(noisy, mean, std, model)
                rows.append({**info, "scored_frames": len(target), "noise_sd_8bit": int(round(255 * sd)),
                             "method": name, "training_seed": seed, **image_metrics(prediction, target, 1.0),
                             "temporal_increment_rmse": increment_rmse(prediction, target)})
    write_json(root / "held_out_clips.json", [info for info, _ in test])
    write_csv(root / "results.csv", rows)
    print(f"video complete: {len(rows)} clip-condition-method rows", flush=True)


if __name__ == "__main__":
    main()
