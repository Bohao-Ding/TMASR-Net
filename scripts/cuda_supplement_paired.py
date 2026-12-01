"""Public paired two-photon input, independent calibration and ROI endpoints."""
from __future__ import annotations

import cv2
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.signal import find_peaks

from cuda_supplement_common import DATA, write_json

RECORDINGS = ("zebrafish_01", "mouse_04", "mouse_05")
FRAMES = 1800
TRAIN_END = 900
VAL_END = 1200
FPS = 30.0
XY_BORDER = 12
ROI_RADIUS = 4
def prefix_path(recording, role, count=FRAMES):
    safe_bytes = (576 if count == VAL_END else 896) * 1024**2
    for suffix in ("prefix.tif", "accelerated.tif", "prefix.tif.part"):
        source = DATA / f"{recording}_{role}.{suffix}"
        if source.exists() and source.stat().st_size >= safe_bytes:
            return source
    return None


def load_pair(recording, role, count=FRAMES):
    full = DATA / f"{recording}_{role}.npy"
    path = full if count == FRAMES or full.exists() else DATA / f"{recording}_{role}.development.npy"
    if not path.exists():
        source = prefix_path(recording, role, count)
        if source is None:
            raise FileNotFoundError(f"No complete {count}-frame prefix for {recording} {role}")
        partial = path.with_suffix(".tmp")
        with tifffile.TiffFile(source) as original:
            first = original.pages[0]
            staged = np.lib.format.open_memmap(partial, mode="w+", dtype=first.dtype,
                                               shape=(count, *first.shape))
            for index in range(count):
                staged[index] = original.pages[index].asarray()
            del staged
        partial.replace(path)
    return np.load(path, mmap_mode="r")[:count]


def calibrate(low, high):
    low_mean = low.mean(axis=0, dtype=np.float64).astype(np.float32)
    high_mean = high.mean(axis=0, dtype=np.float64).astype(np.float32)
    height, width = low_mean.shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    shift, confidence = cv2.phaseCorrelate(low_mean.copy(), high_mean.copy(), window)
    transform = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
    aligned = cv2.warpAffine(high_mean, transform, (width, height), flags=cv2.INTER_LINEAR)
    margin = XY_BORDER + int(np.ceil(max(abs(x) for x in shift)))
    crop = np.s_[margin:-margin, margin:-margin]
    slope, offset = np.linalg.lstsq(
        np.column_stack((aligned[crop].reshape(-1), np.ones(aligned[crop].size))),
        low_mean[crop].reshape(-1), rcond=None,
    )[0]
    corr = np.corrcoef(aligned[crop].reshape(-1), low_mean[crop].reshape(-1))[0, 1]
    p01, p99 = np.percentile(low[:, margin:-margin, margin:-margin], [1, 99])
    return {"high_relative_shift_xy": list(shift), "phase_correlation_response": float(confidence),
            "aligned_mean_correlation": float(corr), "high_to_low_gain": float(slope),
            "high_to_low_offset": float(offset), "score_margin": margin,
            "low_calibration_p01": float(p01), "low_calibration_p99": float(p99)}


def map_reference(high, info):
    margin = info["score_margin"]
    height, width = high.shape[1:]
    dx, dy = info["high_relative_shift_xy"]
    transform = np.float32([[1, 0, -dx], [0, 1, -dy]])
    mapped = np.empty((len(high), height - 2 * margin, width - 2 * margin), dtype=np.float32)
    for index, frame in enumerate(high):
        aligned = cv2.warpAffine(frame.astype(np.float32), transform, (width, height))
        mapped[index] = aligned[margin:-margin, margin:-margin]
    return mapped * np.float32(info["high_to_low_gain"]) + np.float32(info["high_to_low_offset"])


def fixed_rois(reference_calibration):
    variation = gaussian_filter(reference_calibration.std(axis=0, dtype=np.float64), 2)
    is_maximum = variation == maximum_filter(variation, size=2 * ROI_RADIUS + 5)
    r = ROI_RADIUS
    is_maximum[:r] = is_maximum[-r:] = False
    is_maximum[:, :r] = is_maximum[:, -r:] = False
    points = np.argwhere(is_maximum & (variation >= np.quantile(variation, 0.8)))
    strengths = variation[points[:, 0], points[:, 1]]
    return points[np.argsort(-strengths, kind="stable")[:48]]


def project(movie, points):
    r = ROI_RADIUS
    dy, dx = np.nonzero(np.hypot(*np.ogrid[-r:r+1, -r:r+1]) <= r)
    yy = points[:, 0, None] + dy - r
    xx = points[:, 1, None] + dx - r
    return movie[:, yy, xx].mean(axis=-1, dtype=np.float64)


def temporal_agreement(low_calibration, high_calibration, points):
    low, high = project(low_calibration, points), project(high_calibration, points)
    normalized = [(x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-12) for x in (low, high)]
    return {str(lag): float(np.mean(normalized[0][3:-3] * normalized[1][3+lag:len(high)-3+lag]))
            for lag in range(-3, 4)}


def reference_events(test_traces, calibration_traces):
    following, before = 20, 28
    differences = np.diff(calibration_traces, axis=0)
    noise = (1.4826 / np.sqrt(2)) * np.median(
        np.abs(differences - np.median(differences, axis=0)), axis=0
    )
    for roi, trace in enumerate(test_traces.T):
        for index in find_peaks(trace, prominence=max(3 * noise[roi], 1e-9), distance=30)[0]:
            if index < before or index + following >= len(trace):
                continue
            baseline = float(np.median(trace[index-before:index-8]))
            height = float(trace[index] - baseline)
            if baseline > 0 and height > 3 * noise[roi]:
                yield int(roi), int(index), baseline


def event_scores(method_traces, reference, events, field, frame_start=VAL_END + 2):
    rows = []
    for roi, index, common_f0 in events:
        peak = slice(index - 4, index + 5)
        pre = slice(index - 28, index - 8)
        area = slice(index - 6, index + 21)
        levels = []
        for trace in (reference[:, roi], method_traces[:, roi]):
            local_baseline = float(np.median(trace[pre]))
            peak_frame = int(trace[peak].argmax())
            amplitude = (float(trace[peak].max()) - local_baseline) / common_f0
            event_area = float(((trace[area] - local_baseline) / common_f0).sum() / FPS)
            levels.append((local_baseline, peak_frame, amplitude, event_area, float(trace[peak].max())))
        actual, predicted = levels
        rows.append({**field, "roi": roi, "frame": frame_start + index,
                     "reference_peak_dff": actual[2], "estimate_peak_dff": predicted[2],
                     "signed_relative_peak_error": (predicted[2] - actual[2]) / actual[2],
                     "peak_shift_ms": (predicted[1] - actual[1]) * 1000 / FPS,
                     "reference_auc_dff_s": actual[3], "estimate_auc_dff_s": predicted[3],
                     "signed_auc_error_dff_s": predicted[3] - actual[3],
                     "signed_baseline_error_dff": (predicted[0] - actual[0]) / common_f0,
                     "signed_peak_level_error_dff": (predicted[4] - actual[4]) / common_f0})
    return rows


def prepare_reference(low, high, output):
    calibration_low, calibration_high = low[TRAIN_END:VAL_END], high[TRAIN_END:VAL_END]
    info = calibrate(calibration_low, calibration_high)
    calibrated = map_reference(calibration_high, info)
    points = fixed_rois(calibrated)
    margin = info["score_margin"]
    info["roi_count"] = len(points)
    info["roi_centres_yx_in_scoring_crop"] = points.tolist()
    info["calibration_roi_temporal_correlation_by_frame_lag"] = temporal_agreement(
        calibration_low[:, margin:-margin, margin:-margin], calibrated, points
    )
    write_json(output / "calibration.json", info)
    reference = map_reference(high[VAL_END+2:-2], info)
    reference_traces = project(reference, points)
    events = list(reference_events(reference_traces, project(calibrated, points)))
    return info, points, reference, reference_traces, events
