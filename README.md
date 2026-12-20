# TMASR-Net

[中文](README.zh-CN.md)

Self-supervised denoising for calcium-imaging movies. TMASR-Net observes 60 neighbouring frames, filters two temporal maps and uses the nearest 12 frames to refine each estimate.

On a 490 × 490 grid, conversion reduces inference cost from **1.639 to 0.686 GMAC per output frame** without further training.

## Quick start

Use Python 3.10+ and PyTorch 2.8+. With a trained 60-neighbour checkpoint and a low-signal NumPy movie:

```sh
python -m pip install -e .
python scripts/denoise_tmasr.py best.pt movie.npy denoised.npy
```

[Training and reproduction](docs/tmasr.md) · [Python examples](docs/usage.md) · [Data and licensing](docs/data_and_licensing.md)

Recordings and checkpoints are not distributed. [MIT License](LICENSE).
