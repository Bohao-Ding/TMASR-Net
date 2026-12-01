"""Test current-frame corrections and untrained controls on a fresh long-window interval."""
import numpy as np
import torch

from cuda_supplement_common import SEEDS, hardware, image_metrics, initialise, write_csv, write_json
from cuda_supplement_paired import event_scores, map_reference, project, reference_events
from prepare_spectral_evidence import DATA, OUTPUT
from run_spectral_paired import RECORDS, event_readout, prefix, spatial
from run_spectral_windows import MatchedCentres, architecture
from spectral_innovation import fit_spectra, frequency_grid, gain_map, reconstruct


@torch.inference_mode()
def prediction(clip, mean, std, margin, model, width=30):
    frames = []
    inner = slice(margin, -margin or None)
    for inputs, _ in MatchedCentres(clip, mean, std, width).batches():
        estimate = inputs.mean(1) if model is None else model(inputs)[:, 0]
        frames.append((estimate[:, inner, inner] * std + mean).contiguous().cpu().numpy())
    return np.concatenate(frames)


def single_frame(raw, sigma):
    _, radius, _ = frequency_grid(raw.shape[1:])
    gain = torch.exp(-2 * np.pi**2 * sigma**2 * radius.square())
    return reconstruct(raw, np.zeros(raw.shape, dtype=np.float32), gain)


def run(record):
    area, out = DATA / "long_control", OUTPUT / "long_control" / record
    early = prefix(record, "low")
    mean, std = float(early[:100].mean()), float(early[:100].std())
    info, points, m = spatial(record)
    cal = early[1200:1500]
    calraw = cal[30:-30, m:-m, m:-m]
    calref = map_reference(prefix(record, "high")[1230:1470], info)
    reftracks = project(calref, points)
    scale = info["low_calibration_p99"] - info["low_calibration_p01"]
    black = info["low_calibration_p01"]
    settings = {s: float(np.mean((single_frame(calraw, s) - calref)**2, dtype=np.float64))
                for s in (.5, 1., 2., 3., 4., 6.)}
    sigma = min(settings, key=settings.get)
    fitted = []
    # Finish all per-recording calibration before opening its independent test interval.
    for seed in (-1, *SEEDS):
        name, model = "Mean60", None
        if seed != -1:
            name, model = "TMASR60", architecture("TMASR", 30)
            path = OUTPUT / "windows" / record / "training/w30/TMASR" / str(seed) / "best.pt"
            model.load_state_dict(torch.load(path, weights_only=True)["model"])
            model.eval()
        prior = prediction(cal, mean, std, m, model)
        fit = fit_spectra(cal[28:-28, m:-m, m:-m], prior)
        gaussian = gain_map(prior.shape[1:], fit, "gaussian")
        innovation = project(reconstruct(calraw, prior, gaussian), points) - project(prior, points)
        residual = reftracks - project(prior, points)
        innovation -= innovation.mean(0)
        residual -= residual.mean(0)
        alpha = float(np.clip(np.sum(innovation * residual) / np.sum(innovation**2), 0, 1))
        fitted.append((name, seed, model, fit, alpha))
    write_json(out / "calibration.json", {"hardware": hardware(), "reference_interval": [1200, 1500],
               "test_interval": [4125, 4775], "single_frame_calibration_mse": settings, "single_sigma": sigma,
               "priors": [{"method": n, "seed": s, "roi_alpha": a, "gains": f} for n, s, _, f, a in fitted]})
    low, high = [np.load(area / f"{record}_{role}.npy", mmap_mode="r") for role in ("low", "high")]
    raw = low[30:-30, m:-m, m:-m]
    ref = map_reference(high[30:-30], info)
    truth = project(ref, points)
    caltrace = project(map_reference(prefix(record, "high")[900:1200], info), points)
    events = list(reference_events(truth, caltrace))
    target = event_readout(truth, events)
    images, scores = [], []

    def score(label, seed, image):
        field = {"recording": record, "method": label, "seed": seed}
        tracks = project(image, points)
        images.append({**field, **image_metrics(image.astype(np.float32, copy=False) - black, ref - black, scale),
                       "centres": len(raw), "roi_corr": np.mean([np.corrcoef(a,b)[0,1] for a,b in zip(tracks.T, truth.T)])})
        rows = event_scores(tracks, truth, events, field, 4155)
        for row, value, reference in zip(rows, event_readout(tracks, events), target):
            row["fixed_relative_error"] = (value - reference) / reference
        scores.extend(rows)

    score("Raw", -1, raw)
    score("SingleGaussian", -1, single_frame(raw, sigma))
    for name, seed, model, fit, alpha in fitted:
        base = prediction(low, mean, std, m, model)
        score(name, seed, base)
        score(name + "+colored", seed, reconstruct(raw, base, gain_map(base.shape[1:], fit, "colored")))
        filtered = reconstruct(raw, base, gain_map(base.shape[1:], fit, "gaussian"))
        score(name + "+gaussian", seed, filtered)
        score(name + "+ROIcal", seed, base + alpha * (filtered - base))
    write_csv(out / "images.csv", images)
    write_csv(out / "events.csv", scores)
    print(record, len(raw), len(events), "centres/events", flush=True)


if __name__ == "__main__":
    initialise()
    for recording in RECORDS:
        run(recording)
