"""Tutorial 1 的 MLP 对照与二维 CNN。两个模型均返回未经 softmax 的 logits。"""
from math import prod

from torch import nn


class BaselineMLP(nn.Module):
    def __init__(self, image_size=(128, 128), channels=1, num_classes=4):
        super().__init__()
        # 灰度默认 1 × 128 × 128 = 16,384，保留课程的 128 单元隐藏层。
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(channels * prod(image_size), 128),
            nn.ReLU(), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class BrainTumorCNN(nn.Module):
    def __init__(self, image_size=(128, 128), channels=1, num_classes=4):
        super().__init__()
        # 首层步长为 2，控制在 CPU 上的计算量。默认空间尺寸 128→64→32→16。
        self.features = nn.Sequential(
            nn.Conv2d(channels, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name, image_size, channels, num_classes):
    """使用扫描所得类别数建立模型；预测时用权重文件中的同组参数重建。"""
    choices = {"mlp": BaselineMLP, "cnn": BrainTumorCNN}
    if name not in choices:
        raise ValueError(f"不支持的模型 {name!r}，可选 mlp、cnn。")
    if len(image_size) != 2 or min(image_size) < 8 or channels not in (1, 3):
        raise ValueError("需要两个不小于 8 的图像尺寸，通道数须为 1 或 3。")
    if num_classes < 2:
        raise ValueError("分类任务至少需要两个类别。")
    return choices[name](image_size, channels, num_classes)
