# TMASR-Net

[English](README.md)

TMASR-Net 用于钙成像影片的自监督降噪。模型观测目标帧前后共 60 帧，空间网络只处理两张时间投影图，再用最近的 12 帧校正输出。

在 490 × 490 网格上，转换后每输出帧的推理计算量从 **1.639 降至 0.686 GMAC**，无需重新训练。

## 快速开始

使用 Python 3.10+ 和 PyTorch 2.8+。准备好 60 邻帧模型权重和 NumPy 格式的低信号录像后运行

```sh
python -m pip install -e .
python scripts/denoise_tmasr.py best.pt movie.npy denoised.npy
```

[训练与复现](docs/tmasr.md) · [Python 示例](docs/usage.md) · [数据与许可](docs/data_and_licensing.md)

仓库不含录像或模型权重。原创代码采用 [MIT 许可](LICENSE)。
