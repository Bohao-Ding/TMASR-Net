# Event ROC: frame indexing and results

This report documents the corrected original-frame lookup used for the published event-detection endpoints. Existing seed-0 simulation checkpoints were evaluated in FP32. The [result catalog](../results/README.md) also contains the complementary signed-amplitude diagnostics.

## What changed and why

Prediction row 0 represents original frame 2. The old evaluator used the original event frame as a row number, shifting both peak and baseline windows by two frames. The corrected calculation looks up each original frame explicitly: peak `[t_e-2,t_e+2]`, baseline median `[t_e-8,t_e-4]`. Positive and negative windows use the same mapping.

The saved ROC curve also used to sort points by false-positive rate alone and omitted the final endpoint. It now follows descending score thresholds, including `(0,0)` and `(1,1)`; curve integration agrees with the independently computed rank AUC. This curve repair does not change the rank-based scalar AUC.

## Corrected final endpoints

Each noise condition uses signal seed 300, Poisson peak 16 or 32, Gaussian SD 0.03, 30 events from cells 3–7, and 708 overlapping no-event windows from cells 0–2. The score is projected peak fluorescence minus the preceding median. Sensitivity uses the negative-score 95th percentile. This is a nominal 5% operating point; the empirical FPR is measured, not bounded by assumption.

| Model | Peak | AUC | Descriptive bootstrap 95% interval | Sensitivity (%) | Empirical FPR (%) |
|---|---:|---:|---|---:|---:|
| TMASR-Net | 16 | 1.000000 | 1.000000–1.000000 | 100.0 | 5.085 |
| TMASR-Net | 32 | 1.000000 | 1.000000–1.000000 | 100.0 | 5.085 |
| Full-resolution MSE network | 16 | 0.999812 | 0.999247–1.000000 | 100.0 | 5.085 |
| Full-resolution MSE network | 32 | 1.000000 | 1.000000–1.000000 | 100.0 | 5.085 |
| Factor-4 rearrangement control | 16 | 0.997646 | 0.994114–0.999953 | 100.0 | 4.802 |
| Factor-4 rearrangement control | 32 | 0.999341 | 0.997974–1.000000 | 100.0 | 5.085 |
| Temporal mean | 16 | 0.998258 | 0.995009–0.999953 | 100.0 | 5.085 |
| Temporal mean | 32 | 0.999153 | 0.997363–1.000000 | 100.0 | 4.944 |

The full-precision values, thresholds, counts and bootstrap bounds are in [results.csv](../results/results.csv). The 1,000-draw, seed-0 bootstrap resamples diagnostic event/window scores. Its intervals are descriptive: negative windows overlap, the two movies share a signal seed, and event-bearing and non-event cell types differ. They do not measure independent-film or biological replication.

TMASR-Net has AUC 1.000000 at both noise levels, while every arm reaches 100% sensitivity at this threshold. The ROC diagnostic is therefore close to its ceiling even for temporal averaging. It supports event separability in this simulator; amplitude and peak-time errors answer different questions and remain the dynamic-response endpoints. This correction does not establish a new denoising-quality or biological-fidelity advantage.

## Calculation checks

Original-frame window tests cover several prediction start offsets and non-contiguous rows. Corrected event scores equal the independently implemented amplitude-diagnostic values. sklearn rank AUC agrees with saved AUC and curve integration for all eight conditions. Checkpoint and input-configuration identities are unchanged.
