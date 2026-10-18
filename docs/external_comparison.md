# Native comparisons and saved-amplitude diagnostics

Updated 18 October 2026. [Experiment definitions](../results/experiments.csv) and [all scalar endpoints](../results/results.csv) now include the completed seed-0 native comparisons, existing paired bootstrap and post-hoc signed-amplitude summaries. No training, model evaluation or bootstrap rerun was needed for this release.

TMASR-Net combines a full-resolution temporal-mean estimate with compact sub-pixel residual correction under whole-centre-frame exclusion. Its headline parameter and isolated-forward savings are relative to reproduced DeepInterpolation with matched 60-neighbour inputs. The native comparisons below use the four-neighbour TMASR-Net configuration and each external method's native information rule.

## Methods and comparison conditions

| Method | Parameters | Input and completed training |
|---|---:|---|
| TMASR-Net | 123,076 | Four neighbours, centre excluded; existing validation-selected model, 75 epochs |
| FAST | 13,572 | Native four-frame groups with output-frame access; terminal model, 100 epochs |
| CellMincer | 3,196,034 | Native 13-frame inputs plus block statistics and trends; terminal model, 80,000 updates |
| DeepCAD-RT | 1,020,337 | Native 3D patches with output-frame access; terminal model, 10 epochs |

All use seed 0 and the same recording training blocks; losses, sampling and statistical conditioning remain native. Scored centres have a common 75-frame boundary purge. PSNR is computed against observed noisy frames, and SSIM is the standard local endpoint. The evaluation segments were inspected in earlier work. The older **adapted DeepCAD-RT architecture control** remains a separate experiment with 1,459,585 parameters; it must not be confused with this native implementation.

## Complete evaluation coverage

| Method | 01.00 PSNR (dB) | 01.01 | 03.00 |
|---|---:|---:|---:|
| TMASR-Net | 15.7768 | 28.3922 | 13.3417 |
| FAST | 16.1931 | 29.1522 | 13.8214 |
| CellMincer | 21.0824 | 31.8897 | 12.4831 |
| DeepCAD-RT | 15.8186 | 28.5600 | 13.4600 |

All twelve evaluation blocks are retained. FAST is smaller and has higher observed-frame PSNR than TMASR-Net here; DeepCAD-RT also scores higher on all three records. CellMincer's direction varies by recording. Input access and block statistics differ, so these profiles do not isolate the effect of information rules or establish clean-signal fidelity. The results locate the framework among related approaches without a claim of being the smallest or best method overall.

## Validation coverage and fixed-weight sensitivity

The scalar catalog retains all 24 native method–record–block results. CellMincer/01.00 validation is explicitly flagged `NUMERICALLY_UNSTABLE_NATIVE_OUTPUT`: PSNR −97.7918 dB. It is excluded from stable validation aggregation, and there is **no stable complete three-record CellMincer validation mean**. The other 23 blocks remain normal native endpoints.

The fixed-weight diagnosis identified amplified correlation features at 512 constant-zero pixels. A guard zeroed 34 correlation channels only at those pixels and obtained **21.1524 dB** on the same 187 validation centres. This is published as a distinct post-hoc sensitivity experiment, not a replacement for the native result or evidence that training was repaired. The saved native evaluation result remains 21.0824 dB. Constant-zero pixels in training/evaluation were not audited by this diagnosis.

CellMincer/01.01's earlier preprocessing adaptation is separate: a positive empirical variance floor and an affine-equivalent polynomial time basis made the native preprocessing executable while retaining the network, loss, sampling and training endpoint. Task histories, interruption records, logs and weights are not part of this scalar-results release.

## Conditional paired bootstrap

The published intervals were already computed using 10,000 paired draws, resampling records and moving time blocks with equal record weights. Block lengths are 150 frames with 75/300-frame sensitivities. They condition on fixed seed-0 models and do not estimate training-seed variation. Few records and short blocks limit interval interpretation.

At the default 150-frame block length, native-minus-TMASR-Net observed-frame PSNR differences are:

| Method | Block | Mean difference (dB) | Descriptive 95% interval |
|---|---|---:|---|
| FAST | Validation | 0.5414 | [0.4097, 0.7339] |
| FAST | Evaluation | 0.5520 | [0.4179, 0.7600] |
| CellMincer | Evaluation | 2.6482 | [−0.8714, 5.3058] |
| DeepCAD-RT | Validation | 0.1065 | [0.0382, 0.1603] |
| DeepCAD-RT | Evaluation | 0.1093 | [0.0427, 0.1678] |

The full CSV includes local-SSIM differences and all block-length sensitivities. The common validation subset 01.01/03.00 is explicitly post hoc and uses the same two records for every method. Its CellMincer difference is 1.3345 dB, interval [−0.7848, 3.4493] dB. This does not restore the three-record validation estimand or imply statistical equivalence or clean-denoising superiority.

## Signed-amplitude analysis from saved values

Signed relative bias is `(predicted amplitude − true amplitude) / true amplitude`. Negative values indicate underestimation; the absolute endpoint measures distortion regardless of direction. Each model has **30 underlying signal events at two noise levels**, yielding 60 repeated observations rather than 60 independent events. Overall and five waveform-specific summaries are shared, without new confidence intervals.

| Model | Mean signed relative bias | Mean absolute relative error |
|---|---:|---:|
| Temporal mean | −0.168950 | 0.249217 |
| Factor-4 rearrangement control | −0.170478 | 0.252956 |
| TMASR-Net | −0.150785 | 0.389530 |
| Full-resolution MSE network | −0.165095 | 0.490967 |

Decay underestimation and broad-pulse overshoot coexist. Larger absolute error cannot be described simply as greater overall attenuation. This saved-simulator analysis complements the [corrected near-ceiling event ROC](event_roc_correction.md); neither establishes biological event fidelity.

## Costs and release scope

The 3.7–4.2-fold acceleration remains the isolated matched-60-neighbour DeepInterpolation/TMASR-Net forward comparison on RTX 5070 Ti. Native execution seconds in the CSV are **shared-GPU resource diagnostics**, including method-specific transfers/stitching/CPU consumption, not a balanced isolated-speed benchmark. CellMincer preprocessing is separately recorded; the other methods' absent preprocessing measurements are not published as zero-cost estimates.

Existing narrow-window file-processing costs remain separate: full-resolution MSE versus TMASR-Net totals are 7.8179/9.8127, 8.6194/8.2644 and 7.8811/8.7353 ms/output. Those timers include TIFF reads, per-output preprocessing, transfers, forward execution and CPU consumption; they exclude model loading, normalization-statistics fitting and output serialization to disk. Two rounds describe cache-filling/reuse benchmarking, not a two-pass network requirement. There is no consistent file-processing speed advantage in this series.

This release contains derived scalar endpoints and explanations. It does not publish manuscript text/PDFs, original or reconstructed image arrays, ROI traces, checkpoints, native training logs, new configuration scripts or checksum manifests. Original Neurofinder recordings remain at their provider; the full local source-data candidate and persistent repository deposit remain separate publication tasks. Stable machine identifiers are retained for historical traceability; presentation uses descriptive model names.
