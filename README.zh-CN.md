# TMASR-Net

[English](README.md)

TMASR-Net（temporal-mean-anchored subpixel residual network）是一种用于钙成像视频自监督降噪的神经网络，采用 PyTorch 实现。训练时，网络根据目标帧之前和之后各 30 帧预测含噪目标帧，无需无噪声参考图像。

## 方法与计算量

[![TMASR-Net 推理架构、双时间投影和有界校正](docs/jei/architecture_tmasr.png)](docs/jei/architecture_tmasr.png)

**TMASR-Net 推理过程。**（a）利用目标帧前后各 30 帧重建目标帧。（b）两组时间权重及其对应的投影图与卷积核。（c）利用最近的 12 帧进行有界校正。图中示例取自 [X. Li 的小鼠钙成像数据](https://doi.org/10.5281/zenodo.6321543)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。

训练完成后，[模型转换程序](src/deepinterpolation_improve/tmasr.py)将 60 帧输入投影为两幅图像。第一幅图像为按比例缩放的时间均值图，第二幅图像使用从已训练网络第一层提取的权重来表征信号随时间的变化。网络对这两幅图像进行空间滤波，再利用目标帧前后各 6 帧对预测结果进行有界校正。转换过程无需重新训练。

在 490 × 490 像素的分辨率下，转换后每个输出帧所需的乘加运算次数（MACs）从 16.39 亿次降至 6.86 亿次，**减少了 58.1%**。[计算量统计](docs/jei/README.md#3-check-the-result)不包括两种模型共有的时间均值计算、逐元素运算和数据传输。实际推理耗时取决于硬件和软件配置。

## 安装与验证

请在仓库根目录下使用 Python 3.10 或更高版本运行以下命令。项目依赖 PyTorch 2.8 或更高版本。测试使用合成数据，可在 CPU 上运行，无需下载成像数据或预训练权重。

```sh
python -m pip install -e ".[test]"
python -m pytest -q tests/paper_evidence_v1/test_tmasr.py
```

## 视频降噪

仓库不提供原始视频或训练好的模型权重。可按照[训练指南](docs/jei/README.md#1-obtain-a-60-neighbour-checkpoint)在 CUDA 环境下训练模型。若已有以 60 帧为输入的模型权重文件（`best.pt`，状态字典存放在 `model` 键下），可运行以下命令在 CPU 上推理。使用 GPU 时，请添加 `--device cuda`。

```sh
python scripts/denoise_tmasr.py best.pt movie.npy denoised.npy
```

| 参数 | 使用说明 |
|---|---|
| `movie.npy` | 按时间顺序排列的 NumPy 数组，形状为 `(T, H, W)`。图像高度和宽度均须为偶数，且各自至少为 16 像素。 |
| `--prefix original_low.npy` | 默认使用输入视频的前 100 帧计算归一化参数。处理截取的片段时，建议提供空间裁剪范围相同的原始视频。片段长度为 61–99 帧时，必须提供此参数。 |
| `denoised.npy` | 指定尚不存在的输出文件。输出数组的形状为 `(T − 60, H, W)`，数据类型为 `float32`，保留原始像素强度单位。 |

输入视频至少需要 61 帧。索引从 0 开始，输出帧 `i` 对应输入帧 `i + 30`。视频首尾各 30 帧缺少完整的时间窗口，因此不生成对应的输出帧。由于预测需要用到后续帧，该方法适用于离线分析。

## 文档与数据

- [训练、模型转换与评估](docs/jei/README.md)介绍双投影模型、评估所用的时间窗口及数据来源。
- [Python 示例](docs/usage.md)介绍未压缩的主干网络和通用训练接口。
- [历史实验与结果](archive/README.md)与[配套数据](evidence/README.md)记录早期网络结构和对照实验。其中的运行时间仅适用于各项实验所测试的配置。

原创代码采用 [MIT 许可证](LICENSE)。外部数据与软件的使用条件见[数据获取与许可说明](docs/data_and_licensing.md)和[第三方声明](THIRD_PARTY_NOTICES.md)。
