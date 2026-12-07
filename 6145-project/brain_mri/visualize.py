"""保存无界面 PNG 图表。指标文件使用 0~1，准确率曲线显示百分比。"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), constrained_layout=True)
    epochs = [r["epoch"] for r in history]
    for ax, key, title, unit in zip(axes, ["loss", "acc"],
                                   ["Cross-entropy loss", "Accuracy (%)"], [1, 100]):
        for split, color in [("train", "#125f78"), ("val", "#b65528")]:
            ax.plot(epochs, [r[f"{split}_{key}"] * unit for r in history],
                    ".-", label=split, color=color)
        ax.set(xlabel="Epoch", ylabel=title)
        if key == "acc":
            ax.set_ylim(0, 101)
        if len(epochs) <= 15:
            ax.set_xticks(epochs)
        ax.legend()
        ax.grid(axis="y", alpha=.2)
    _save(fig, path)


def plot_confusion(metrics, split, path):
    labels = metrics["class_names"]
    cm = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.3, 5), constrained_layout=True)
    heat = ax.imshow(cm, cmap="Blues", vmin=0)
    fig.colorbar(heat, ax=ax, label="Images")
    ax.set(xlabel="Predicted class", ylabel="True class",
           title=f"Confusion matrix | {split} (n={int(cm.sum())})")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for (i, j), count in np.ndenumerate(cm):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if count > cm.max() * .55 else "#132d40")
    _save(fig, path)


def plot_samples(samples, classes, split, path):
    """每个真类至多两张，展示推理输入、真类、预测类和最大 softmax 值。"""
    ncols = min(4, len(samples))
    nrows = math.ceil(len(samples) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.4 * nrows),
                             squeeze=False, constrained_layout=True)
    fig.suptitle(f"Sample predictions | {split}")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (x, true, pred, prob) in zip(axes.flat, samples):
        # 反归一化 [-1,1]，再将 CHW 转为显示所需的 HWC 或 HW。
        img = ((x + 1.0) / 2.0).clamp(0, 1)
        img = img[0] if img.shape[0] == 1 else img.permute(1, 2, 0)
        ax.imshow(img.numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"True: {classes[true]}\nPred: {classes[pred]} ({prob:.1%})",
                     color="#176346" if true == pred else "#a22b1a", fontsize=9)
    _save(fig, path)
