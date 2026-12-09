# TMASR-Net

[English](README.md)

TMASR-Net 用于钙成像影片的自监督降噪。模型将邻帧的全分辨率均值作为初始估计，再用子像素网格上的网络学习校正。部署时可把输入重排合入首层卷积。

## 快速开始

需要 Python 3.10+ 和 PyTorch 2.8+。安装适配设备的 PyTorch 后，在仓库根目录运行：

```sh
python -m pip install -e .
```

~~~python
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant

model = create_variant("paper_subpixel_b8d3_mse", input_channels=4)
~~~

输入是留出中心帧的邻帧栈。[Python 使用说明](docs/usage.md)提供训练和推理示例。

## 钙成像评估

在四条已解码录像上，折叠版处理耗时为 **1.83–2.11 ms/输出帧**，快于本实验测试的 FAST 和 DeepCAD-RT PyTorch 实现。另测预热 TIFF 路径时，折叠版相对同权重显式重排版在两种执行模式下均提速。相对匹配的全分辨率模型，折叠版在 CUDA Graph 回放下更快，在 eager 模式下略慢。

五轮 DeepCAD-RT 在相近参考 PSNR 下取得了更低的固定时刻光学幅值误差。在独立留出的鼠中，固定权重换帧显示，放电时刻及之后的输入解释了对称模型相对原始荧光的大部分尖峰前超额。

[钙成像实验复现](docs/calcium_imaging_reproduction.md) · [早期实验](results/README.md) · [数据来源与许可](docs/data_and_licensing.md)

原始录像、重建数组和训练权重需自行取得或生成。项目原创代码采用 [MIT 许可](LICENSE)。
