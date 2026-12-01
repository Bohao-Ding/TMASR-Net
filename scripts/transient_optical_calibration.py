"""Use a separate optical calibration interval to target image or event error."""
import numpy as np

from cuda_supplement_paired import ROI_RADIUS, map_reference, project, reference_events
from transient_models import bounded_fit, correct, fit_innovation


def fit_events(raw, base, reference, points, optical_events, margin):
    crop = np.s_[:, margin:-margin, margin:-margin]
    signal = project(base[crop], points)
    features = []
    for direction in ([1., 0.], [0., 1.]):
        candidate = correct(raw, base, direction, vertical_only=True)
        features.append(project(candidate[crop] - base[crop], points))
    features = np.stack(features, axis=-1)
    rows, targets = [], []
    for roi, idx, _ in optical_events:
        pre = slice(idx-28, idx-8)
        amplitude = reference[idx, roi] - reference[pre, roi].mean()
        if amplitude <= 0:
            continue
        current = signal[idx, roi] - signal[pre, roi].mean()
        impulse = features[idx, roi] - features[pre, roi].mean(axis=0)
        rows.append(impulse / amplitude)
        targets.append((amplitude - current) / amplitude)
    if not rows:
        return [0.0, 0.0]
    matrix = np.asarray(rows)
    return bounded_fit(matrix.T @ matrix, matrix.T @ targets)


def prepare_reference_fit(high, spatial_calibration):
    info, points, baseline = spatial_calibration
    reference = map_reference(high[2:-2], info)
    projected = project(reference, points)
    optical_events = list(reference_events(projected, baseline))
    return reference, projected, optical_events, points, info["score_margin"]


def fit_followup(raw, base, std, named, data):
    reference, projected, optical_events, points, margin = data
    fit = {f"{named}+Vertical": fit_innovation(raw, base, std, vertical_only=True)}
    if named == "Wide":
        crop = np.s_[:, margin:-margin, margin:-margin]
        fit["Wide+OpticalMSE"] = fit_innovation(raw[crop], base[crop], std, vertical_only=True, reference=reference)
        fit["Wide+OpticalEvent"] = fit_events(raw, base, projected, points, optical_events, margin)
        raw_trace, base_trace = project(raw[crop], points), project(base[crop], points)
        fit["Wide+ROIIndependent"] = [fit_roi_cross_stripes(raw[crop], base[crop], points)]
        fit["Wide+ROIOptical"] = [fit_roi_events(raw_trace, base_trace, projected, optical_events)]
    return fit


def fit_roi_cross_stripes(raw, base, points):
    """Estimate shared residual energy from disjoint pixel rows in fixed ROIs."""
    radius = ROI_RADIUS
    dy, dx = np.nonzero(np.hypot(*np.ogrid[-radius:radius+1, -radius:radius+1]) <= radius)
    y = points[:, 0, None] + dy - radius
    x = points[:, 1, None] + dx - radius
    residual = raw[:, y, x] - base[:, y, x]
    first = residual[:, :, dy % 2 == 0].mean(axis=-1, dtype=np.float64)
    second = residual[:, :, dy % 2 == 1].mean(axis=-1, dtype=np.float64)
    first -= first.mean(axis=0)
    second -= second.mean(axis=0)
    weight = 2 * np.sum(first * second) / np.sum(first**2 + second**2)
    return float(np.clip(weight, 0, 1))


def fit_roi_events(raw, base, reference, optical_events):
    numerator, denominator = 0.0, 0.0
    delta = raw - base
    for roi, idx, _ in optical_events:
        pre = slice(idx-28, idx-8)
        truth = reference[idx, roi] - reference[pre, roi].mean()
        if truth <= 0:
            continue
        baseline = base[idx, roi] - base[pre, roi].mean()
        feature = (delta[idx, roi] - delta[pre, roi].mean()) / truth
        numerator += feature * (truth - baseline) / truth
        denominator += feature**2
    return float(np.clip(numerator / denominator, 0, 1)) if denominator else 0.0
