# TMASR-Net

基于时间均值锚定与紧凑亚像素残差网络的自监督图像序列降噪与重建，在无需干净参考的条件下兼顾重建质量与计算效率。

[English](README.md) | [中文](README.zh-CN.md)

**TMASR-Net（Temporal-Mean-Anchored Sub-pixel Residual Network）**从邻帧预测中心帧。无参数的全分辨率邻帧均值绕过编码器—解码器；残差分支保留未平均的邻帧，在面积缩至四分之一的网格上联合处理时间与空间相位通道。零初始化输出头使初始预测等于邻帧均值。通过排除中心帧，实现无需干净参考的自监督训练。

![DeepInterpolation 与 TMASR-Net](results/figure/architecture_comparison.png)

残差 U-Net 的编码器宽度为 8/16/32、瓶颈为 64，输出头零初始化。实验使用 Neurofinder 钙成像记录和仿真序列。

## 核心结果

在匹配的 **w30（60 邻帧）** 条件下，相对复现的原版架构 DeepInterpolation：

| 指标 | TMASR-Net 结果 |
|---|---|
| 参数量 | **139,204**，原版为 15,704,769，减少 **112.8 倍** |
| 卷积算术量 | 减少 **80.4–83.9 倍** |
| 独立模型前向 | 相对 DI-MAE，同一设备、batch 1、FP16、channels-last 下提速 **3.7–4.2 倍** |
| 观测帧验证 PSNR | 相对 DI-MSE，三条记录各自降低均小于 **0.009 dB**；验证集选模后的结果 |

前向计时使用 DI-MAE 对照，PSNR 使用 DI-MSE 对照。以上为匹配条件下的模型级测量。文件处理成本、原生外部方法及其输入条件分别报告。

**[浏览全部已完成实验](results/README.md)** · [实验目录](results/experiments.csv) · [完整标量结果](results/results.csv)

目录共 **136 个实验条目、17,117 行标量结果**，涵盖容量、设计对照、时间窗口、仿真、ROI 分析、原生 FAST/CellMincer/DeepCAD-RT 比较及条件配对 bootstrap。正常完成的对照均保留，包括未改善基线的结果。

## 安装

需要 Python 3.10+ 和 PyTorch 2.8+。按 CPU 或 CUDA 环境安装适合的 PyTorch 后：

```sh
git clone https://github.com/Bohao-Ding/TMASR-Net.git
cd TMASR-Net
python -m venv .venv
```

PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活；Linux/macOS 使用 `source .venv/bin/activate`，然后执行：

```sh
python -m pip install -e ".[test]"
```

为兼容已有代码，Python 分发名保留 `dip-lite-denoising`，导入名为 `deepinterpolation_improve`，实验命令为 `dip-evidence`。

## 创建 TMASR-Net

```python
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant

model = create_variant("paper_subpixel_b8d3_mse", input_channels=60)
model.eval()
```

输入形状为 `[batch, neighbours, height, width]`，不包含目标帧。w2 使用 `input_channels=4`，参数为 123,076。模型注册标识保留以兼容已有实验；`compact_di` 是另一个全分辨率对照模型。

[Python 使用说明](docs/usage.md)提供数据、训练和推理示例；[复现说明](docs/reproduction.md)介绍历史设计研究和本地数据路径配置。

## 文档导航

| 文档 | 内容 |
|---|---|
| [完整结果](results/README.md) | 实验分类、测量定义和完整标量表 |
| [中文技术说明](docs/technical_report.zh-CN.md) · [English](docs/technical_report.md) | 框架、匹配比较、设计对照与测量范围 |
| [原生方法比较](docs/external_comparison.md) | 评估性能、输入条件、条件 bootstrap 及有符号幅值 |
| [事件 ROC](docs/event_roc_correction.md) | 修正后的帧索引及事件检测指标 |
| [Python 使用说明](docs/usage.md) | 模型创建与可复用训练、推理接口 |
| [钙成像实验复现](docs/calcium_imaging_reproduction.md) | 独立光学评分区间、因果窗口对照、冻结动物队列及 DeepCAD-RT 比较 |
| [复现说明](docs/reproduction.md) | 数据路径与历史冻结研究 |
| [历史证据](evidence/README.md) | 容量和设计研究的来源表格 |
| [数据与许可](docs/data_and_licensing.md) | 数据来源、公开范围及第三方条款 |

## 数据与来源

原始记录从 [Neurofinder](https://github.com/codeneuro/neurofinder) 获取。本仓库公开代码、派生标量和解释性图示，不分发原始或重建影像数组及训练权重。真实记录 PSNR 对照带噪观测帧；干净参考指标来自仿真。结果分别注明划分、种子、指标及计时条件。

框架图使用 OpenAI imagegen 生成，并于 2026 年 10 月 17 日修订；接口未提供模型版本。数值结果来自实验记录。

连续序列自监督学习思想源于 Lecoq 等的 [DeepInterpolation，Nature Methods（2021）](https://doi.org/10.1038/s41592-021-01285-2)。本仓库为独立 PyTorch 实现；自主编写代码采用 [MIT](LICENSE)，方法与第三方来源见 [NOTICE](NOTICE.md) 和 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)。
