"""Correct a frozen temporal predictor with the current frame's spatial spectrum."""
import math

import numpy as np
import torch
import torch.nn.functional as F

RADIAL_EDGES = (1/64, 1/32, 1/16, 1/8, 1/4, 1/2)
GROUPS = 1 + 4 * (len(RADIAL_EDGES) + 1)
PAD = 16
SIGMA = 3.0


def frequency_grid(shape):
    height, width = (n + 2*PAD for n in shape)
    y = torch.fft.fftfreq(height, device="cuda")[:, None].abs()
    x = torch.fft.rfftfreq(width, device="cuda")[None, :]
    radius = (x.square() + y.square()).sqrt()
    ring = torch.bucketize(radius, torch.tensor(RADIAL_EDGES, device="cuda"))
    orientation = torch.where(x == 0, 0, torch.where(y == 0, 1, torch.where(x >= y, 2, 3)))
    labels = 1 + ring*4 + orientation
    labels[0, 0] = 0
    multiplicity = torch.ones_like(radius) * 2
    multiplicity[:, 0] = 1
    if width % 2 == 0:
        multiplicity[:, -1] = 1
    return labels, radius, multiplicity


def spectrum(frames):
    padded = F.pad(frames[:, None].float(), (PAD,)*4, mode="reflect")[:, 0]
    return torch.fft.rfft2(padded, norm="ortho")


@torch.inference_mode()
def fit_spectra(low, base, reference=None):
    """Fit per-band linear gains on a dedicated calibration movie."""
    labels, _, multiplicity = frequency_grid(base.shape[1:])
    counts = torch.bincount(labels.flatten(), multiplicity.flatten(), minlength=GROUPS).double()
    powers = torch.zeros((3, *labels.shape), dtype=torch.float64, device="cuda")
    for start in range(0, len(base), 12):
        stop = min(start+12, len(base))
        raw = torch.as_tensor(np.ascontiguousarray(low[start+1:stop+3]), device="cuda").float()
        prior = torch.as_tensor(np.ascontiguousarray(base[start:stop]), device="cuda").float()
        innovation = spectrum(raw[1:-1] - prior)
        difference = spectrum(raw[2:] - 2*raw[1:-1] + raw[:-2])
        powers[0] += innovation.abs().square().sum(0, dtype=torch.float64)
        powers[1] += difference.abs().square().sum(0, dtype=torch.float64) / 6
        if reference is not None:
            target = torch.as_tensor(np.ascontiguousarray(reference[start:stop]), device="cuda")
            powers[2] += (spectrum(target-prior)*innovation.conj()).real.sum(0, dtype=torch.float64)
    power = [torch.bincount(labels.flatten(), (p*multiplicity).flatten(), minlength=GROUPS)
             / (len(base)*counts.clamp_min(1)) for p in powers]
    return from_powers(*power, counts, len(base), reference is not None)


def from_powers(residual, noise, cross, counts, frames, optical):
    white = (noise*counts).sum()/counts.sum()
    denominator = residual.clamp_min(1.e-18)
    gains = {"colored": (1-noise/denominator).clamp(0,1).tolist(),
             "white": (1-white/denominator).clamp(0,1).tolist()}
    if optical:
        gains["optical"] = (cross/denominator).clamp(0,1).tolist()
    return {"gains": gains, "residual_power": residual.tolist(), "noise_power": noise.tolist(),
            "cross_power": cross.tolist(), "mode_count": counts.tolist(), "calibration_frames": frames}


def pool_spectra(fits):
    frames = [f["calibration_frames"] for f in fits]
    powers = [torch.tensor(np.average([f[k] for f in fits], axis=0, weights=frames)) for k in
              ("residual_power", "noise_power", "cross_power")]
    return from_powers(*powers, torch.tensor(fits[0]["mode_count"]), sum(frames),
                       "optical" in fits[0]["gains"])


def gain_map(shape, fit, kind):
    labels, radius, _ = frequency_grid(shape)
    gaussian = torch.exp((-2*math.pi**2*SIGMA**2)*radius.square())
    if kind == "gaussian":
        return gaussian
    key = "colored" if kind == "protected" else kind
    gain = torch.tensor(fit["gains"][key], device="cuda")[labels]
    return torch.maximum(gain, gaussian) if kind == "protected" else gain


def apply_gain(raw, base, gain):
    padded_shape = tuple(n+2*PAD for n in raw.shape[-2:])
    correction = torch.fft.irfft2(spectrum(raw-base)*gain, s=padded_shape, norm="ortho")
    return base + correction[:, PAD:-PAD, PAD:-PAD]


@torch.inference_mode()
def reconstruct(low, base, gain):
    result = np.empty_like(base, dtype=np.float32)
    for start in range(0, len(base), 16):
        block = slice(start,start+16)
        raw = torch.as_tensor(np.ascontiguousarray(low[block]), device="cuda").float()
        prior = torch.as_tensor(np.ascontiguousarray(base[block]), device="cuda").float()
        result[block] = apply_gain(raw, prior, gain).cpu().numpy()
    return result
