"""逐图核对同一批真实目标类图像的预测迁移，仅导出汇总计数。"""
import csv
import json
from pathlib import Path

import torch

from dataset import MRIDataset
from train_eval import load_checkpoint


@torch.inference_mode()
def write_target_transitions(baseline_dir, run_dir, cfg, manifest, split, target, mistaken_as, device):
    """行是基线预测，列是改进预测；与两份官方评估的对应行交叉校验。"""
    baseline_dir, run_dir = Path(baseline_dir), Path(run_dir)
    names = manifest["class_names"]
    i, j, k = names.index(target), names.index(mistaken_as), len(names)
    rows = manifest["splits"][split]
    support = sum(row[1] == i for row in rows)
    if not support:
        raise ValueError(f"{split} 中没有标签为 {target} 的图像")
    models, expected = [], []
    for root in (baseline_dir, run_dir):
        net, meta = load_checkpoint(root / "cnn" / "best.pth", device)
        if meta["classes"] != names or meta["split_manifest_sha256"] != cfg.manifest_sha256:
            raise ValueError("配对分析中的权重与划分或类别表不匹配")
        models.append(net)
        metrics = json.loads((root / "cnn" / f"{split}_metrics.json").read_text(encoding="utf-8"))
        expected.append(metrics["confusion_matrix"][i])
    dataset = MRIDataset(cfg, rows, augment=False)
    batches = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                                          num_workers=cfg.num_workers)
    table = torch.zeros((k, k), dtype=torch.long)
    for images, labels in batches:
        keep = labels == i
        if not keep.any():
            continue
        # 保留原评估批次形状。两个模型同时处理相同的输入，再提取目标类行。
        x = images.to(device)
        before, after = [net(x).argmax(1).cpu()[keep] for net in models]
        table += torch.bincount(k * before + after, minlength=k*k).reshape(k,k)
    if table.sum(1).tolist() != expected[0] or table.sum(0).tolist() != expected[1]:
        raise ValueError("配对预测计数与已记录的混淆矩阵不一致，请核对权重与评估输入")
    output = run_dir / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    counts = table.tolist()
    out = dict(split=split, true_class=target, support=support, label_order=names,
               rows="baseline prediction", columns="improved prediction", transition_counts=counts,
               mistaken_as=mistaken_as, original_mistakes_to_destination=sum(counts[j]),
               now_correct=counts[j][i], still_same_mistake=counts[j][j],
               now_other_wrong_class=sum(counts[j])-counts[j][i]-counts[j][j],
               newly_predicted_destination=sum(row[j] for n, row in enumerate(counts) if n != j))
    (output / "target_transitions.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "target_transitions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["baseline_prediction / improved_prediction", *names])
        writer.writerows([name, *row] for name, row in zip(names, counts))
    return out
