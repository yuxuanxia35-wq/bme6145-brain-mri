"""同一训练和评估流程服务于两种模型。仅按验证集选择权重。"""
import csv
import json
import math
from pathlib import Path

import torch
from torch import nn

from models import build_model


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def _train_epoch(model, loader, criterion, optimizer, device):
    # 上一轮评估调用了 eval()，每轮都要恢复 Dropout 的训练行为。
    model.train()
    loss_sum, weight_sum, correct, n = 0., 0., 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ValueError("训练损失不是有限值，请检查输入和学习率。")
        loss.backward()
        optimizer.step()
        n += labels.numel()
        # CrossEntropyLoss(mean) 的分母在加权时为本批真值对应权重之和。
        batch_weight = (labels.numel() if criterion.weight is None
                        else criterion.weight[labels].sum().item())
        loss_sum += loss_value * batch_weight
        weight_sum += batch_weight
        correct += (logits.detach().argmax(dim=1) == labels).sum().item()
    if not n:
        raise ValueError("训练集为空，无法更新模型。")
    return loss_sum / weight_sum, correct / n


def training_objective(cfg, dataset, classes, device):
    """从训练样本标签计算权重；真实数据集直接读划分清单，无须遍历像素或改变随机状态。"""
    if hasattr(dataset, "rows"):
        labels = (label for _, label in dataset.rows)
    elif hasattr(dataset, "targets"):
        labels = dataset.targets
    elif hasattr(dataset, "tensors"):  # TensorDataset（例如内存中的单元测试）
        labels = dataset.tensors[1]
    else:
        labels = (dataset[i][1] for i in range(len(dataset)))
    counts = [0] * len(classes)
    for label in labels:
        i = int(label)
        if not 0 <= i < len(classes):
            raise ValueError(f"训练标签 {i} 超出类别索引范围。")
        counts[i] += 1
    if not counts or not all(counts):
        raise ValueError("训练划分必须包含每个标签的有效样本。")
    mode = getattr(cfg, "class_weighting", "none")
    target = getattr(cfg, "target_class", "meningioma")
    factor = getattr(cfg, "target_weight", 1.)
    if mode not in ("none", "balanced") or not math.isfinite(factor) or factor <= 0:
        raise ValueError("类别加权方式须为 none 或 balanced，目标类别乘数须为有限正数。")
    weights = ([sum(counts) / (len(counts) * n) for n in counts]
               if mode == "balanced" else [1.] * len(counts))
    if factor != 1.:
        if target not in classes:
            raise ValueError(f"找不到需要加权的类别 {target!r}。实际类别为 {list(classes)}。")
        weights[classes.index(target)] *= factor
    weight_tensor = (torch.tensor(weights, dtype=torch.float32, device=device)
                     if mode == "balanced" or factor != 1. else None)
    info = dict(class_weighting=mode, target_class=target, target_weight=factor,
                train_class_counts=dict(zip(classes, counts)), class_weights=dict(zip(classes, weights)),
                validation_and_test_loss="unweighted cross-entropy")
    return nn.CrossEntropyLoss(weight=weight_tensor), info


def metrics_from_confusion(cm, classes):
    """行是真值，列是预测。零分母的指标记为 0，宏平均给予每个类别相同权重。"""
    n = int(cm.sum())
    if not n:
        raise ValueError("评估集为空，无法计算指标。")
    per_class = {}
    for i, name in enumerate(classes):
        tp, support, predicted = int(cm[i, i]), int(cm[i].sum()), int(cm[:, i].sum())
        per_class[name] = {
            "precision": tp / predicted if predicted else 0.,
            "recall": tp / support if support else 0.,
            "f1": 2 * tp / (support + predicted) if support + predicted else 0.,
            "support": support,
        }
    return {
        "class_names": list(classes), "support": n,
        "accuracy": int(cm.diag().sum()) / n,
        "macro_f1": sum(m["f1"] for m in per_class.values()) / len(classes),
        "per_class": per_class, "confusion_matrix": cm.tolist(),
    }


@torch.inference_mode()
def evaluate(model, loader, classes, device, keep_samples=False):
    model.eval()
    k = len(classes)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = 0.
    cm = torch.zeros(k, k, dtype=torch.long)
    examples = [[] for _ in classes]
    for images, labels in loader:
        logits = model(images.to(device))
        loss_sum += criterion(logits, labels.to(device)).item()
        preds = logits.argmax(dim=1).cpu()
        labels = labels.cpu()
        cm += torch.bincount(k * labels + preds, minlength=k * k).reshape(k, k)
        if keep_samples:
            # 有序验证集通常先遍历一个类，每个真类独立收集，避免整页图都来自第一类。
            for i, y in enumerate(labels.tolist()):
                if len(examples[y]) < 2:
                    p = logits[i].softmax(dim=0).max().item()
                    examples[y].append((images[i].detach().cpu().clone(), y, int(preds[i]), p))
    metrics = metrics_from_confusion(cm, classes)
    metrics["loss"] = loss_sum / metrics["support"]
    if not math.isfinite(metrics["loss"]):
        raise ValueError("评估损失不是有限值，请检查输入和权重。")
    return metrics, [example for group in examples for example in group]


def load_checkpoint(checkpoint, device):
    """从本工程生成的权重重建模型；推理函数和离线评估共享此入口。"""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"找不到权重文件 {checkpoint}，请先运行训练。")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    required = {"model_name", "image_size", "channels", "classes", "state_dict"}
    if not isinstance(state, dict) or required.difference(state):
        raise ValueError("权重不含本工程需要的模型和标签信息，请使用训练生成的 best.pth。")
    classes = state["classes"]
    if (not isinstance(classes, (tuple, list)) or len(classes) != 4
            or not all(isinstance(s, str) and s for s in classes) or len(set(classes)) != 4):
        raise ValueError("权重文件中的四个类别名称缺失或重复。")
    model = build_model(state["model_name"], state["image_size"], state["channels"], len(classes))
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval(), state


def _save_evaluation(model, loader, classes, out_dir, device, split):
    from visualize import plot_confusion, plot_samples
    if split not in ("train", "val", "test"):
        raise ValueError("未知的数据划分，应为 train、val 或 test。")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics, samples = evaluate(model, loader, classes, device, keep_samples=True)
    _write_json(out_dir / f"{split}_metrics.json", metrics)
    plot_confusion(metrics, split, out_dir / f"{split}_confusion.png")
    plot_samples(samples, classes, split, out_dir / f"{split}_samples.png")
    return metrics


def evaluate_checkpoint(checkpoint, loader, classes, out_dir, device, split):
    model, state = load_checkpoint(checkpoint, device)
    if list(classes) != list(state["classes"]):
        raise ValueError(f"数据标签顺序 {classes} 与权重的标签顺序 {state['classes']} 不符。")
    return _save_evaluation(model, loader, classes, out_dir, device, split)


def _write_history(out_dir, history):
    _write_json(out_dir / "history.json", history)
    with (out_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def fit(name, cfg, loaders, classes, out_dir, device):
    """保存到指定模型目录。首选验证集 macro-F1，相同时选较低验证损失。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.epochs < 1:
        raise ValueError("epochs 必须至少为 1。")
    model = build_model(name, cfg.image_size, cfg.channels, len(classes)).to(device)
    criterion, objective = training_objective(cfg, loaders["train"].dataset, classes, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history, best_key = [], None
    best_path = out_dir / "best.pth"
    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = _train_epoch(model, loaders["train"], criterion, optimizer, device)
        val, _ = evaluate(model, loaders["val"], classes, device)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val["loss"], val_acc=val["accuracy"], val_macro_f1=val["macro_f1"]))
        target_metrics = val["per_class"].get(objective["target_class"])
        if target_metrics is not None:
            for key in ("precision", "recall", "f1"):
                history[-1][f"val_target_{key}"] = target_metrics[key]
        _write_history(out_dir, history)
        print(f"[{name} {epoch}/{cfg.epochs}] loss {train_loss:.4f} / {val['loss']:.4f}"
              f" | acc {train_acc:.1%} / {val['accuracy']:.1%} | val macro-F1 {val['macro_f1']:.4f}",
              flush=True)
        key = (val["macro_f1"], -val["loss"])
        if best_key is None or key > best_key:
            best_key = key
            # 仅存张量和简单类型，无须反序列化自定义 Python 对象。
            state = dict(model_name=name, image_size=list(cfg.image_size), channels=cfg.channels,
                         classes=list(classes), epoch=epoch, val_macro_f1=key[0],
                         seed=cfg.seed, split_manifest_sha256=cfg.manifest_sha256, training_objective=objective,
                         state_dict=model.state_dict())
            temp = best_path.with_suffix(".tmp")
            torch.save(state, temp)
            temp.replace(best_path)
    from visualize import plot_history
    plot_history(history, out_dir / "learning_curves.png")
    model, state = load_checkpoint(best_path, device)
    summary = dict(model_name=name, best_epoch=state["epoch"], training_objective=objective,
                   selection="highest validation macro-F1, then lowest validation loss",
                   parameters=sum(p.numel() for p in model.parameters()))
    for split in ("val", "test"):
        if loaders.get(split) is not None:
            summary[split] = _save_evaluation(model, loaders[split], classes, out_dir, device, split)
    _write_json(out_dir / "summary.json", summary)
    return summary
