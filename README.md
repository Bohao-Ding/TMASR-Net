# TMASR-Net

[中文](README.zh-CN.md)

TMASR-Net denoises calcium-imaging movies without clean training targets. It adds a learned subpixel correction to the full-resolution mean of neighbouring frames. At inference, the input rearrangement can be folded into the first convolution.

## Quick start

Requires Python 3.10+ and PyTorch 2.8+. From a clone of this repository, with a PyTorch build installed for your device:

```sh
python -m pip install -e .
```

~~~python
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant

model = create_variant("paper_subpixel_b8d3_mse", input_channels=4)
~~~

The input is a stack of neighbouring frames with the centre frame withheld. See [Python usage](docs/usage.md) for training and inference.

## Calcium-imaging benchmarks

On four recordings, the folded implementation took **1.83–2.11 ms per returned frame** on already decoded clips, faster than the tested PyTorch implementations of FAST and DeepCAD-RT. In the separate warm TIFF benchmark, folding improved both execution modes relative to the same-weight explicit rearrangement. Relative to the matched full-resolution model, it was faster with CUDA Graph replay and slightly slower in eager mode.

Five-epoch DeepCAD-RT gave lower fixed-time optical amplitude error at similar reference PSNR. In held-out mice, exchanging frames at or after the spike at fixed weights accounted for most of the symmetric model's excess pre-spike contrast over raw fluorescence.

[Reproduce the calcium-imaging experiments](docs/calcium_imaging_reproduction.md) · [Earlier experiments](results/README.md) · [Data sources and licensing](docs/data_and_licensing.md)

Raw recordings, reconstruction arrays and trained checkpoints are obtained or generated separately. Project-authored code is under the [MIT License](LICENSE).
