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

On four decoded recordings (442 × 442 to 492 × 492 pixels), folded TMASR-Net took **1.83–2.11 ms per output frame** on the test platform. Five-epoch DeepCAD-RT had lower amplitude error at similar PSNR.

[Reproduction guide](docs/calcium_imaging_reproduction.md) · [Protocols and parameters](docs/calcium_protocol.md) · [Data and licensing](docs/data_and_licensing.md)

Recordings and checkpoints are separate. Project code uses the [MIT License](LICENSE).
