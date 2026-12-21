# TMASR-Net

[简体中文](README.zh-CN.md)

TMASR-Net (temporal-mean-anchored subpixel residual network) is a PyTorch implementation of a self-supervised method for denoising calcium imaging videos. During training, the network predicts each noisy target frame from the 30 frames before it and the 30 frames after it. Training requires no clean reference images.

## Method and computational cost

[![TMASR-Net inference architecture, temporal projections and bounded correction](docs/jei/architecture_tmasr.png)](docs/jei/architecture_tmasr.png)

**TMASR-Net at inference.** (a) The network predicts a frame from its 60 neighbours. (b) Each temporal projection is shown with its weights, image and spatial kernels. (c) The nearest 12 frames guide the bounded correction. Image crops and derived maps use [mouse calcium imaging data by X. Li](https://doi.org/10.5281/zenodo.6321543) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

After training, the [conversion procedure](src/deepinterpolation_improve/tmasr.py) projects the 60 input frames onto two images. One represents the scaled temporal mean. The other captures temporal variation using weights derived from the trained first layer. The network applies spatial filters to these two images and refines the prediction with a bounded correction based on the six nearest frames on each side. Conversion requires no further training.

At 490 × 490 pixels, conversion reduces the number of multiply–accumulate operations (MACs) per output frame by **58.1%**, from 1.639 to 0.686 billion. The [operation count](docs/jei/README.md#3-check-the-result) excludes the shared mean, elementwise operations and data transfers. Actual inference time depends on the hardware and software configuration.

## Installation and verification

Run the following commands from the repository root with Python 3.10 or later. The package requires PyTorch 2.8 or later. The tests use synthetic inputs and run on CPU without recordings or pretrained weights.

```sh
python -m pip install -e ".[test]"
python -m pytest -q tests/paper_evidence_v1/test_tmasr.py
```

## Denoising a recording

The repository does not include recordings or trained weights. To train a compatible model on CUDA, follow the [training guide](docs/jei/README.md#1-obtain-a-60-neighbour-checkpoint). If you already have a 60-frame checkpoint (`best.pt` with the state dictionary under `model`), run the following command on CPU. Add `--device cuda` for GPU inference.

```sh
python scripts/denoise_tmasr.py best.pt movie.npy denoised.npy
```

| Argument | Requirements |
|---|---|
| `movie.npy` | A NumPy array of shape `(T, H, W)` in chronological order. Both spatial dimensions must be even and at least 16 pixels. |
| `--prefix original_low.npy` | By default, the script normalizes intensities using the first 100 input frames. For an excerpt, supply the original recording with the same spatial crop. This option is required for clips of 61–99 frames. |
| `denoised.npy` | A new output path. The script saves a `float32` array of shape `(T − 60, H, W)` in the original intensity units. |

The model needs at least 61 frames. Output frame `i` corresponds to input frame `i + 30` using zero-based indexing. The first and last 30 frames lack a complete window. Because predictions use future frames, the method is intended for offline analysis.

## Documentation and data

- [Training, conversion and evaluation](docs/jei/README.md) describes the two-projection model, evaluation windows and recording sources.
- [Python examples](docs/usage.md) cover the uncompressed backbone and the general training interface.
- [Historical experiments and results](archive/README.md) and [supporting evidence](evidence/README.md) document earlier architectures and experiments. Their runtime measurements apply to the configurations tested in those studies.

Original code is available under the [MIT License](LICENSE). See [data access and licensing](docs/data_and_licensing.md) and [third-party notices](THIRD_PARTY_NOTICES.md) for the terms applicable to external resources.
