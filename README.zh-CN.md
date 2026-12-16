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

在四条已解码录像（442 × 442 至 492 × 492 像素）上，折叠版在本实验平台耗时 **1.83–2.11 ms/输出帧**。五轮 DeepCAD-RT 在相近 PSNR 下的幅值误差更低。

[复现步骤](docs/calcium_imaging_reproduction.md) · [实验协议与参数](docs/calcium_protocol.md) · [数据来源与许可](docs/data_and_licensing.md)

录像和权重单独获取。项目原创代码采用 [MIT 许可](LICENSE)。
