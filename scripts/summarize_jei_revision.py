"""Assemble JEI tables from frozen events and recorded inference timings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "artifacts/spectral_evidence_20261127"
RECORDS = {"zebrafish_01": "Zebrafish", "mouse_04": "Mouse 04",
           "mouse_05": "Mouse 05", "fly_01": "Fly"}
AMPLITUDE_METHODS = ("Raw", "Mean4", "Wide", "TMASR-w30", "FAST", "DeepCAD-RT-notebook")
NATIVE_METHODS = ("Folded TMASR (60)", "FAST", "DeepCAD-RT (5 epochs)")


def amplitude_summary(evidence):
    rows, quartiles = [], []
    for recording in RECORDS:
        frozen = pd.read_csv(evidence / "native" / recording / "events.csv")
        notebook = pd.read_csv(evidence / "native_notebook" / recording / "events.csv")
        data = pd.concat([frozen, notebook], ignore_index=True)
        expected = data[data.method == "Raw"].set_index(["roi", "frame"]).sort_index()
        strength = (expected.reference_peak_dff.rank(method="first") - 1) * 4 // len(expected) + 1
        for method in AMPLITUDE_METHODS:
            comparison = data[data.method == method].set_index(["roi", "frame"]).sort_index()
            if not expected.index.is_unique or not expected.index.equals(comparison.index):
                raise ValueError(f"Mismatched event keys for {recording}, {method}")
            if not np.allclose(expected.reference_peak_dff, comparison.reference_peak_dff):
                raise ValueError(f"Mismatched reference for {recording}, {method}")
            error = comparison.fixed_relative_error * 100
            fields = dict(recording=recording, method=method)
            rows.append(dict(**fields, events=len(error), signed_pct=error.mean(),
                             absolute_pct=error.abs().mean(), median_absolute_pct=error.abs().median()))
            for q, subset in error.groupby(strength):
                quartiles.append(dict(**fields, strength_quartile=int(q), events=len(subset),
                                      median_reference_peak=expected.loc[subset.index, "reference_peak_dff"].median(),
                                      signed_pct=subset.mean(), absolute_pct=subset.abs().mean()))
    return pd.DataFrame(rows), pd.DataFrame(quartiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT,
                        help="Directory containing native, native_notebook, jei_native and summary")
    evidence = parser.parse_args().evidence
    native = evidence / "jei_native"
    paths = [native / recording / "timing.csv" for recording in RECORDS]
    amplitude, quartiles = amplitude_summary(evidence)
    latency = pd.concat(map(pd.read_csv, paths), ignore_index=True)
    groups = latency.groupby(["recording", "method"], sort=False)
    expected = {(r, m) for r in RECORDS for m in NATIVE_METHODS}
    if (set(groups.groups) != expected or not groups.size().eq(3).all()
            or not latency.output_frames.eq(650).all() or not latency.input_frames.eq(800).all()
            or latency.duplicated(["recording", "method", "round"]).any()):
        raise ValueError("Expected three distinct rounds per recording and method (800 inputs, 650 outputs)")
    metrics = groups[["ms_per_output", "forward_ms_per_output"]].median()
    metrics["low_ms"] = groups.ms_per_output.min()
    metrics["high_ms"] = groups.ms_per_output.max()
    amplitude.to_csv(native / "amplitude.csv", index=False)
    quartiles.to_csv(native / "amplitude_quartiles.csv", index=False)
    metrics.to_csv(native / "timing_summary.csv")
    latency.to_csv(native / "timing_rounds.csv", index=False)
    quality = pd.concat([pd.read_csv(path.with_name("quality.csv")) for path in paths]).set_index(["recording", "method"])
    original = pd.read_csv(evidence / "summary/native.csv").set_index(["recording", "method"])
    original_methods = dict(zip(NATIVE_METHODS, ("TMASR-w30", "FAST", "DeepCAD-RT-notebook")))
    quality["published_reference_psnr_db"] = [original.loc[(rec, original_methods[m]), "psnr_db"]
                                               for rec, m in quality.index]
    quality["delta_db"] = quality.psnr_db - quality.published_reference_psnr_db
    quality.to_csv(native / "quality_check.csv")
    print(metrics.round(3).to_string(), quality[["psnr_db", "delta_db"]].round(4).to_string(), sep="\n")

    folded = pd.read_csv(evidence / "summary/folded_timing.csv")
    folded = folded[folded.window == 30].set_index(["recording", "method", "execution"])
    medians = folded.groupby(["method", "execution"])[["forward_p50_ms", "device_ring_ms"]].median()
    wall = medians.device_ring_ms.unstack("method")
    print("Median TIFF time reduction from folding (%)")
    print((100 * (1 - wall.Folded / wall.OneMean)).round(1).to_string())


if __name__ == "__main__":
    main()
