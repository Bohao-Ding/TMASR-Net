"""Local simulation and clean-reference diagnostics; never a clean training target."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from ...data.synthetic import add_poisson_gaussian_noise, generate_synthetic_calcium_movie
from .models import time_offsets


def make_movie(seed: int, peak: float, *, height=64, width=64, frames=256):
    base = generate_synthetic_calcium_movie(frames=frames, height=height, width=width,
        cells=8, seed=seed, poisson_peak=0, gaussian_std=0, return_truth=True)
    footprints = base["footprints"]
    # Bound physical intensities by construction, without fitting a clean-data
    # normalization constant that could enter self-supervised training.
    footprints = footprints / max(1., float(footprints.sum(axis=0).max()))
    rng = np.random.default_rng(seed + 20000)
    t = np.arange(frames, dtype=np.float64)
    u = t / max(frames - 1, 1)
    traces = np.zeros((8, frames), dtype=np.float64)
    traces[0] = .2
    traces[1] = .1 + .3 * u
    traces[2] = .1 + .3 * (u - .5)**2
    events = []
    for cell in range(3, 8):
        for nominal in range(32, frames - 16, 48):
            centre = nominal + int(rng.integers(-4, 5))
            amplitude = float(rng.uniform(.3, .6))
            if cell in (3, 4, 5):
                sigma = (2., 4., 8.)[cell - 3]
                traces[cell] += amplitude * np.exp(-.5 * ((t-centre)/sigma)**2)
                events.append({"cell": cell, "frame": centre, "kind": f"gaussian_sigma_{sigma}"})
            else:
                for onset in ([centre] if cell == 6 else [centre, centre+4]):
                    delta = np.maximum(t-onset, 0)
                    traces[cell] += amplitude * np.exp(-delta/(8. if cell == 6 else 4.)) * (t >= onset)
                    events.append({"cell": cell, "frame": onset, "kind": "decay" if cell == 6 else "paired_decay"})
    # All prescribed traces stay below one, including paired events.
    clean = (.05 + np.einsum("ct,chw->thw", traces, footprints)).astype(np.float32)
    if clean.min() < 0 or clean.max() > 1:
        raise ValueError("The registered physical simulator exceeded its [0,1] intensity support.")
    noisy, noise = add_poisson_gaussian_noise(clean, seed=seed+10000, poisson_peak=peak,
        gaussian_std=.03, clip_output=False, normalize_clean=False)
    return {"clean": clean, "noisy": noisy, "footprints": footprints,
            "clean_traces": traces.astype(np.float32), "events": events, "background": .05,
            "metadata": {"signal_seed": seed, "noise_seed": seed+10000, "noise": noise,
                         "signal_model": "constant/trend/curvature/Gaussian pulses/decays/paired decays",
                         "frames": frames, "shape": [height, width]}}


class NoisyMovieDataset(Dataset):
    """Only noisy neighbour/centre arrays are exposed to the training loop."""
    def __init__(self, movies, window=2, normalization=None):
        self.noisy = [np.asarray(movie["noisy"], dtype=np.float32) for movie in movies]
        self.offsets = time_offsets(window)
        self.indices = [(m, t) for m, movie in enumerate(self.noisy) for t in range(window, len(movie)-window)]
        if normalization is None:
            count = sum(x.size for x in self.noisy)
            mean = sum(float(x.sum(dtype=np.float64)) for x in self.noisy)/count
            variance = sum(float(np.square(x.astype(np.float64)-mean).sum()) for x in self.noisy)/count
            normalization = (mean, max(variance**.5, 1e-8))
        self.normalization = tuple(normalization)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        movie_index, centre = self.indices[index]
        movie = self.noisy[movie_index]
        mean, std = self.normalization
        neighbours = np.stack([movie[centre+j] for j in self.offsets])
        return {"input": torch.from_numpy((neighbours-mean)/std),
                "target": torch.from_numpy((movie[centre][None]-mean)/std),
                "frame_index": centre}


def local_ssim(prediction, target):
    """11x11 Gaussian, sigma=1.5, population covariance, valid interior, range 1."""
    x, y = torch.from_numpy(prediction).float()[:, None], torch.from_numpy(target).float()[:, None]
    axis = torch.arange(-5, 6).float()
    kernel = torch.exp(-axis.square()/(2*1.5**2))
    kernel /= kernel.sum()
    def smooth(value):
        return F.conv2d(F.conv2d(value, kernel.view(1, 1, 11, 1)), kernel.view(1, 1, 1, 11))
    with torch.no_grad():
        mx, my = smooth(x), smooth(y)
        vx = (smooth(x*x)-mx.square()).clamp_min(0)
        vy = (smooth(y*y)-my.square()).clamp_min(0)
        cov = smooth(x*y)-mx*my
        value = ((2*mx*my+.01**2)*(2*cov+.03**2) /
                 ((mx.square()+my.square()+.01**2)*(vx+vy+.03**2)))
    return float(value.mean())


def diagnostics(prediction, movie, indices):
    """Evaluate fixed footprint demixing; never extract ROIs from predictions."""
    indices = np.asarray(indices)
    prediction = np.asarray(prediction, dtype=np.float32)
    target = movie["clean"][indices]
    per_frame_mse = np.mean((prediction-target)**2, axis=(1, 2), dtype=np.float64)
    basis = np.column_stack((movie["footprints"].reshape(8, -1).T,
                             np.ones(target.shape[1]*target.shape[2])))
    projection = np.linalg.pinv(basis, rcond=1e-6)
    predicted_traces = prediction.reshape(len(indices), -1) @ projection.T
    true_traces = movie["clean_traces"].T
    lookup = {int(t): i for i, t in enumerate(indices)}
    rows = []
    for event in movie["events"]:
        cell, centre = event["cell"], event["frame"]
        search = np.arange(centre-2, centre+3)
        before = np.arange(centre-8, centre-3)
        if not all(int(t) in lookup for t in np.concatenate((search, before))):
            continue
        truth = true_traces[search, cell]
        pred = predicted_traces[[lookup[int(t)] for t in search], cell]
        true_amp = float(truth.max()-np.median(true_traces[before, cell]))
        if true_amp <= 1e-4:
            continue
        pred_amp = float(pred.max()-np.median(predicted_traces[[lookup[int(t)] for t in before], cell]))
        rows.append({**event, "true_amplitude": true_amp, "predicted_amplitude": pred_amp,
                     "relative_amplitude_error": abs(pred_amp-true_amp)/true_amp,
                     "absolute_peak_time_error_frames": abs(int(np.argmax(pred))-int(np.argmax(truth)))})
    if not rows:
        raise ValueError("No evaluable preregistered events.")
    return {"clean_psnr": float(np.mean(-10*np.log10(np.maximum(per_frame_mse, 1e-12)))),
            "clean_mse": float(per_frame_mse.mean()), "local_ssim": local_ssim(prediction, target),
            "amplitude_error": float(np.mean([r["relative_amplitude_error"] for r in rows])),
            "peak_time_error_frames": float(np.mean([r["absolute_peak_time_error_frames"] for r in rows])),
            "footprint_condition_number": float(np.linalg.cond(basis)), "events": rows}


def algorithm_gate(scores, gates):
    full, learned, fixed = (scores[key] for key in ("constrained", "learned", "polynomial"))
    margins = {
        "amplitude_ratio": full["amplitude_error"]/max(learned["amplitude_error"], 1e-12),
        "clean_psnr_delta": full["clean_psnr"]-learned["clean_psnr"],
        "peak_time_error_delta": full["peak_time_error_frames"]-learned["peak_time_error_frames"],
    }
    checks = {
        "amplitude": learned["amplitude_error"] > 1e-12 and margins["amplitude_ratio"] <= gates["simulation_amplitude_error_ratio_max"],
        "clean_psnr": margins["clean_psnr_delta"] >= gates["simulation_clean_psnr_delta_min"],
        "peak_time": margins["peak_time_error_delta"] <= gates["simulation_abs_peak_time_error_delta_max"],
        "better_than_polynomial": full["amplitude_error"] < fixed["amplitude_error"] and
            full["clean_psnr"] >= fixed["clean_psnr"] + gates["simulation_clean_psnr_delta_min"],
        "ablation_support": any(full["amplitude_error"] < scores[name]["amplitude_error"] and
            full["clean_psnr"] >= scores[name]["clean_psnr"] + gates["simulation_clean_psnr_delta_min"]
            for name in ("no_curvature", "unit_cost")),
    }
    return {"passed": all(checks.values()), "checks": checks, "margins": margins}



@torch.no_grad()
def weight_response(model, dataset, budget, centres):
    """FP32 diagnostic summaries of estimator weights, not calibrated variances."""
    if not getattr(model, 'estimators', None):
        return []
    model.eval()
    device = next(model.parameters()).device
    lookup = {t: i for i, (_, t) in enumerate(dataset.indices)}
    rows = []
    for centre in centres:
        budget.check()
        x = dataset[lookup[centre]]['input'][None].to(device)
        frames = [model.encode_frame(x[:, j:j+1]) for j in range(len(model.offsets))]
        for scale, estimator in enumerate(model.estimators):
            features = torch.stack([frame.features[scale] for frame in frames], dim=1)
            costs = torch.stack([frame.costs[scale] for frame in frames], dim=1)
            weights = estimator.weights(features, costs)
            tau = estimator.tau.view(1, -1, 1, 1, 1)
            rows.append(dict(frame=centre, scale=scale,
                mean_weights=weights.mean((0, 2, 3, 4)).cpu().tolist(),
                max_constant_constraint_error=float((weights.sum(1)-1).abs().max()),
                max_linear_constraint_error=float((weights*tau).sum(1).abs().max()),
                mean_second_moment=float((weights*tau.square()).sum(1).mean()),
                mean_squared_weight_sum=float(weights.square().sum(1).mean()),
                negative_weight_fraction=float((weights < 0).float().mean()),
                mean_curvature_cost=float(estimator.curvature(features).mean()),
                minimum_diagonal_cost=float(costs.min()), maximum_diagonal_cost=float(costs.max())))
    return rows
