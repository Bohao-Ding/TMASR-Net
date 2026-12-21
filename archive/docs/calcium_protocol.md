# Calcium-imaging protocol and parameters (archived r10)

For the current model use [two-map TMASR-Net](../../docs/jei/README.md). Table numbers and timing results below refer to the earlier uncompressed model.

[Run the experiments](calcium_imaging_reproduction.md) · [Data sources and licensing](../../docs/data_and_licensing.md) · [Animal manifests and frozen protocols](../../configs/calcium_imaging/)

Frame numbers start at zero. Intervals include the left endpoint and exclude the right. A neighbour count excludes the centre frame. In symmetric runs, window w means w observations on each side. Paths below are relative to artifacts/spectral_evidence_20261127/.

## What to compare

| Result | Input or scoring unit | Where to check |
|---|---|---|
| Main Table 2 and Fig. 3 | 650 common centres per recording, 468 reference events in total | summary/native.csv, jei_native/amplitude.csv, per-recording protocol.json in jei_native/ |
| Table S1 | Cached TIFF, fixed weights, 60 neighbours | summary/folded_timing.csv and summary/folded_equivalence.csv |
| Table S2 | Decoded clips with common outputs | jei_native/timing_rounds.csv, timing_summary.csv and quality_check.csv in the same directory |
| Table S3 | Additional interval, 2,360 centres and 445 events | summary/long_control.csv, Mean60 and TMASR60 |
| Table S4 | Matched grids, 2,960 centres and 528 events | summary/windows.csv, window 2 or 30, methods FullRes, TMASR and Mean |
| Fig. S1 | Peak amplitude quartiles within each recording | jei_native/amplitude_quartiles.csv |
| Fig. S2 | Six-neighbour optical and simulation controls | causal_reference/optical/ and causal_reference/simulation/ |
| Fig. 4 and Tables S5–S7 | Six final mice, equal animal weights | causal_time/audit/ including animals.csv, swap_animals.csv, dense_paired.csv and latency_means.csv |

## Optical training and scoring

The four records are zebrafish_01, mouse_04, mouse_05 and fly_01. Train on low-signal frames [0,900), select checkpoints on [900,1200), and reserve [1200,1500) for additional calibration. Normalize with the first 100 training frames. Use early validation frames to register the high-signal channel, match intensities and fix the crop, 48 variable ROIs (radius four pixels) and the low-signal first-to-99th percentile intensity range.

- **Matched grids.** Train TMASR and FullRes with seeds 0, 1 and 2, 50 epochs, batch 4, Adam at 0.001, halving the rate every 16 epochs. Minimize pixelwise MSE against the withheld noisy centre and select the lowest validation MSE. Both grids and both windows use centres [30,870) for training and [930,1170) for validation. Keep all inputs inside their own block. Score [5680,6420) within [5650,6450). Average seeds within each recording.
- **Additional mean control.** After observing attenuation, specify the additional block before scoring. Reuse the trained models with the same 60 inputs as the arithmetic mean. Trim 30 frames at either end of [4125,4775). Keep this interval separate from Table S4. The correction improved PSNR on all four recordings in both intervals. In the fly, amplitude error rose from 98.4% to 98.9% in S4 and fell from 101.2% to 100.2% in S3.
- **Native comparison.** Score [4875,5525) within [4800,5600). Use seed 0 for the matched 60-neighbour checkpoint, FAST with four-frame multiplexing and 11,200 updates, and the terminal five-epoch DeepCAD-RT notebook fit (seed 0, batch 1, mixed precision, 40% overlap, equal L1 and squared-error weights). Select DeepCAD-RT-notebook in native results. The shorter training schedules are separate controls. Raw is the low-signal observation.
- **Peaks.** Require reference prominence of at least three calibration noise units and separation of at least 30 frames. Subtract each trace's median at offsets [-28,-8). At the reference peak, use 100 × (estimate − reference) / |reference|. Average absolute values for Table 2 and retain signed errors for attenuation. For examples, select the event nearest frame 5200 with 30 common frames on either side, breaking ties by frame then ROI. Use the same 51 × 51 crop and display range within each recording.

## Two timing boundaries

The reference platform used an RTX 5070 Ti, PyTorch 2.12.0+cu130, CUDA 13.0 and cuDNN 9.20. Elapsed time per output is total wall time divided by the returned frame count. Acquisition wait is separate. At 30 Hz the 60-neighbour symmetric model requires one second of future observations.

1. **Cached TIFF.** FP16, batch 1, channels-last, fixed shapes, GPU ring buffer, 128 outputs per recording and five alternating rounds. Compare OneMean (explicit rearrangement) with Folded at identical weights. Both calculate the mean once. For window 30, take the median device_ring_ms over the four recording medians per method and execution mode. Compute 100 × (1 − Folded / OneMean) before rounding. The reported reductions are 17.7% under Graph replay and 8.1% under eager execution. Against FullRes, the folded path was faster with replay and slightly slower in eager mode.
2. **Decoded clips.** Eager FP32 with cuDNN TF32, one warm-up and three timed rounds. From 800 host frames to 650 cropped host outputs, include normalization, transfers, overlapping work and assembly. Exclude model loading, disk reads and camera wait. TMASR stages the clip on the GPU. FAST averages overlapping predictions on the host. DeepCAD-RT uses the test-clip mean, overlapping 150³ tiles, intensity correction and host stitching. Frame sizes were 492² for zebrafish, 490² for mice and 442² for fly. These times compare complete implementations.

## Independent controls

**Six-neighbour tests.** At 30 Hz use offsets (−7, −4, −1, 1, 4, 7) or (−7, −6, −5, −4, −2, −1). Train 15 epochs with seeds 0–2. Trim seven frames from each edge of [6500,6900) for zebrafish and fly and [1850,2250) for mice. Compare event selection and measurement in the same region (301 events) with timing in one subregion and measurement in the opposite one (603 events, both directions). Report relative error for the former and absolute ΔF/F error for the latter. For simulation, use signals 1101–1104 for training, 1105–1106 for validation and 1121–1132 for testing with independent pixel noise and added row noise.

**Electrical timing.** Use distinct development (9), initial confirmation (6) and final audit (6) animals. Train from scratch per mouse on early unlabelled images (seed 0, 15 epochs, batch 4, Adam). For a first sweep of N frames, floor v = 0.2N, c = 0.3N and q = 0.5N. Train on [0,min(900,v)), validate on [v,min(v+300,c)), calibrate on [c,min(c+300,q)) and score [q,N) after boundary guards. Use the first 100 training frames or fewer for normalization. Electrical labels enter only after inference.

- Sym12 samples ±(9, 30, 55, 90, 145, 240) ms. Past12 uses negative lags of 9, 19, 30, 42, 55, 72, 90, 116, 145, 178, 210 and 240 ms. Map to nearest acquired frames and require distinct observations with the intended signs. The maximum absolute lag is matched, the total span differs. The current-frame update adds a Gaussian-filtered observed-minus-predicted image (sigma 3 pixels) to the past-only prediction.
- Use (soma − 0.8 × neuropil) / F0 with the raw calibration 20th percentile as the common positive denominator. Compare one spike with none in [−450,400] ms. Measure baseline over [−200,−40) ms and early response over [25,150) ms. For quiet fluctuation divide the standard deviation of adjacent normalized differences by √2. The stricter waveform subset extends isolation through 550 ms.
- Exchange frames at and after the anchor with each of the two nearest eligible quiet anchors at least 0.85 s away on the same sweep. Average the change over both histories at fixed weights. Compare with excess over raw on the same pairs. The separately trained comparison uses all eligible quiet windows.
- For 100 ms bins, any spike makes a bin positive. Keep events nested within animals. Use 20,000 within-indicator resamples of equally weighted mice for descriptive 95% intervals. Do not pool additional sweeps of confirmation animals with the final cohort.
