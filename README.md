# TMASR-Net

Self-supervised image-sequence denoising and reconstruction with temporal-mean anchoring and compact sub-pixel residual learning.

[English](README.md) | [中文](README.zh-CN.md)

The **Temporal-Mean-Anchored Sub-pixel Residual Network (TMASR-Net)** predicts a centre frame from its temporal neighbours. A parameter-free, full-resolution neighbour mean bypasses the encoder–decoder. The residual branch retains the unaveraged neighbours and jointly processes their temporal and spatial-phase channels on quarter-area grids. A zero-initialized head makes the initial prediction equal to the neighbour mean. Excluding the centre frame enables self-supervised training without clean references.

![DeepInterpolation and TMASR-Net](results/figure/architecture_comparison.png)

The residual U-Net uses encoder widths 8/16/32, a 64-channel bottleneck and a zero-initialized output head. Experiments use Neurofinder calcium-imaging recordings and synthetic sequences.

## Main results

With matched **w30 inputs (60 neighbours)**, compared with reproduced original-architecture DeepInterpolation:

| Measurement | TMASR-Net result |
|---|---|
| Parameters | **139,204**, versus 15,704,769: **112.8-fold reduction** |
| Convolution arithmetic | **80.4–83.9-fold reduction** |
| Isolated model-forward time | **3.7–4.2-fold speedup** versus DI-MAE on the same device, batch 1, FP16, channels-last |
| Observed-frame validation PSNR | Less than **0.009 dB lower than DI-MSE** on each of three recordings; validation-selected checkpoints |

Forward timing uses DI-MAE; the PSNR comparison uses DI-MSE. These are matched model-level measurements. File-processing costs, native-method comparisons and their input conditions are reported separately.

**[Browse all completed experiments](results/README.md)** · [Experiment catalog](results/experiments.csv) · [Full scalar results](results/results.csv)

The catalog contains **136 experiment entries and 17,117 scalar rows**, covering capacity, design controls, temporal windows, simulation, ROI analyses, native FAST/CellMincer/DeepCAD-RT comparisons and conditional paired bootstrap. Completed controls are retained regardless of whether they improve the baseline.

## Installation

Requires Python 3.10+ and PyTorch 2.8+. Install a PyTorch build appropriate for your CPU or CUDA environment, then:

```sh
git clone https://github.com/Bohao-Ding/TMASR-Net.git
cd TMASR-Net
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on Linux/macOS, then:

```sh
python -m pip install -e ".[test]"
```

The Python distribution remains `dip-lite-denoising`; imports use `deepinterpolation_improve`, and the experiment command is `dip-evidence`.

## Create TMASR-Net

```python
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant

model = create_variant("paper_subpixel_b8d3_mse", input_channels=60)
model.eval()
```

Inputs have shape `[batch, neighbours, height, width]` and exclude the target frame. Use `input_channels=4` for w2, with 123,076 parameters. The model identifier preserves compatibility with existing experiments. `compact_di` is a separate full-resolution control.

See [Python usage](docs/usage.md) for dataset, training and inference examples, and [reproduction](docs/reproduction.md) for the historical design-study workflow and local data configuration.

## Documentation

| Document | Contents |
|---|---|
| [Final results](results/README.md) | Experiment categories, measurement definitions and complete scalar tables |
| [Technical explanation](docs/technical_report.md) · [中文](docs/technical_report.zh-CN.md) | Architecture, matched comparisons, design controls and measurement scope |
| [Native comparisons](docs/external_comparison.md) | Evaluation performance, method-specific inputs, conditional bootstrap and signed amplitudes |
| [Event ROC](docs/event_roc_correction.md) | Corrected frame indexing and final event-detection endpoints |
| [Python usage](docs/usage.md) | Model creation and reusable training/inference interfaces |
| [Calcium imaging experiments](docs/calcium_imaging_reproduction.md) | Later optical tests, causal window controls, fixed animal cohorts and DeepCAD-RT comparison |
| [Reproduction](docs/reproduction.md) | Data paths and the locked historical study |
| [Historical evidence](evidence/README.md) | Capacity and design-study source tables |
| [Data and licensing](docs/data_and_licensing.md) | Data sources, public contents and third-party terms |

## Data and provenance

Original recordings are obtained from [Neurofinder](https://github.com/codeneuro/neurofinder). This repository shares code, derived scalar measurements and explanatory artwork; it does not distribute raw/reconstructed image arrays or trained weights. Real-recording PSNR uses noisy observed frames; clean-reference metrics refer to simulation. Split, seed, metric and timing conditions accompany the results.

The architecture schematic was generated with OpenAI imagegen and revised on 17 October 2026; the interface did not expose a model version. Numerical results come from recorded experiments.

The sequence-learning principle follows Lecoq et al., [DeepInterpolation, Nature Methods (2021)](https://doi.org/10.1038/s41592-021-01285-2). This is an independent PyTorch implementation. Independently authored code is covered by [MIT](LICENSE); method and third-party provenance are recorded in [NOTICE](NOTICE.md) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md).
