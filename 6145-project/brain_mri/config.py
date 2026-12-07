"""课程实验默认配置。图像尺寸的顺序始终为 (高, 宽)。"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    data_dir: Path = Path(r"D:\6145-data")
    output_dir: Path = Path("outputs")
    image_size: tuple[int, int] = (128, 128)
    channels: int = 1
    batch_size: int = 32
    lr: float = 0.001
    epochs: int = 10
    seed: int = 42
    num_workers: int = 0
    val_fraction: float = 0.2
    augment: bool = False
    class_weighting: str = "none"
    target_class: str = "meningioma"
    target_weight: float = 1.0
    rotation_degrees: float = 8.0
    brightness_jitter: float = 0.0
    contrast_jitter: float = 0.0
    hflip_prob: float = 0.0
    manifest_sha256: str = ""

    def __post_init__(self):
        self.data_dir = Path(self.data_dir).expanduser()
        self.output_dir = Path(self.output_dir).expanduser()
        self.image_size = tuple(self.image_size)
        if len(self.image_size) != 2 or min(self.image_size) < 8:
            raise ValueError("图像高和宽必须至少为 8 像素")
        if self.channels not in (1, 3):
            raise ValueError("通道数仅支持 1（灰度）或 3（RGB）")
        if self.epochs < 1 or self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("epochs 和 batch_size 必须为正数，num_workers 不能为负")
        if not math.isfinite(self.lr) or self.lr <= 0 or not 0 < self.val_fraction < 1:
            raise ValueError("学习率必须为有限正数，验证比例必须介于 0 和 1 之间")
        if self.class_weighting not in ("none", "balanced"):
            raise ValueError("class_weighting 须为 none 或 balanced")
        if not self.target_class.strip() or not math.isfinite(self.target_weight) or self.target_weight <= 0:
            raise ValueError("目标类别不能为空，target_weight 必须是有限正数")
        for name, limit in (("rotation_degrees", 180), ("brightness_jitter", 1),
                            ("contrast_jitter", 1), ("hflip_prob", 1)):
            if not 0 <= getattr(self, name) <= limit:
                raise ValueError(f"{name} 须在 0 至 {limit} 之间")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed 必须在 0 至 2**32-1 之间")


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int):
    """独立启动两种模型时，重置初始化和训练随机源。"""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 小型卷积网络的 CPU 线程数过大可能减慢单批训练。
    if not torch.cuda.is_available():
        torch.set_num_threads(min(torch.get_num_threads(), os.cpu_count() or 1, 4))


def improvement_defaults():
    """固定本轮实验的初始方案；命令行仍可覆盖学习率、轮数和权重。"""
    return Config(output_dir=Path("improved_cnn"), epochs=12, target_weight=1.75)
