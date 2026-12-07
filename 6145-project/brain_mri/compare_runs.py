"""在相同图像划分上比较原 CNN 和改进 CNN。无需再次加载图像或模型。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def _load(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _read_run(root):
    path = root / "split.json"
    manifest = _load(path)
    config = _load(root / "config.json")
    summary = _load(root / "cnn" / "summary.json")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if config.get("manifest_sha256") != digest:
        raise ValueError(f"实验配置中的清单摘要与文件不匹配：{path}")
    if (not manifest.get("dataset_sha256") or config.get("classes") != manifest["class_names"]
            or summary.get("model_name") != "cnn"):
        raise ValueError(f"无法确认数据指纹、CNN 模型或标签顺序：{root}")
    return manifest, config, summary


def _verify_value(actual, expected):
    # 重算核实指标，防止混用其他划分的 support 或交换行列方向。
    if not math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError(f"已保存的指标与混淆矩阵不匹配 ({actual} vs {expected})")


def _check_metrics(metrics, classes, image_records):
    if metrics["class_names"] != classes or set(metrics["per_class"]) != set(classes):
        raise ValueError("指标文件中的类别或顺序与清单不匹配")
    k = len(classes)
    cm = metrics["confusion_matrix"]
    if (len(cm) != k or any(len(row) != k for row in cm)
            or any(type(n) is not int or n < 0 for row in cm for n in row)):
        raise ValueError("混淆矩阵维度或计数无效")
    counts = [0] * k
    for _, idx in image_records:
        if type(idx) is not int or not 0 <= idx < k:
            raise ValueError("清单类别下标越界")
        counts[idx] += 1
    if [sum(row) for row in cm] != counts or metrics["support"] != sum(counts):
        raise ValueError("混淆矩阵行总计与划分清单的各类有效样本数不一致")
    if min(counts) <= 0:
        raise ValueError("评估集存在无样本类别，无法计算该类召回率")
    f1s = []
    for i, name in enumerate(classes):
        col_sum = sum(row[i] for row in cm)
        tp = cm[i][i]
        f1 = 2 * tp / (counts[i] + col_sum)
        f1s.append(f1)
        truth = dict(support=counts[i], precision=tp / col_sum if col_sum else 0.0,
                     recall=tp / counts[i], f1=f1)
        for metric, value in truth.items():
            _verify_value(metrics["per_class"][name][metric], value)
    _verify_value(metrics["accuracy"], sum(cm[i][i] for i in range(k)) / sum(counts))
    _verify_value(metrics["macro_f1"], sum(f1s) / k)


def _draw(rows, classes, splits, target, mistaken_as, output_dir):
    # 只写 PNG；使用无界面 canvas，在 Colab 导入也不改变 Notebook 的绘图后端。
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Patch

    indexed = {(r["split"], r["scope"], r["label"], r["metric"]): r for r in rows}
    colors = {"baseline": "#65768A", "improved": "#12776C"}
    def bars(ax, labels, data, fmts=None):
        for i, (label, row) in enumerate(zip(labels, data)):
            for key, offset in (("baseline", -.18), ("improved", .18)):
                score = 100 * row[key]
                ax.barh(i + offset, score, .31, color=colors[key], zorder=2)
                suffix = fmts[i][key] if fmts and fmts[i] else ""
                ax.text(score + 1.0, i + offset, f"{score:.1f}{suffix}", va="center",
                        color="#233545", fontsize=9)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - .55, -.55)
        ax.set_xlim(0, 126 if fmts else 113)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color="#E0E6EA", linewidth=.8)
        ax.tick_params(length=0, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)

    def make_fig(size, n):
        fig = Figure(figsize=size, layout="constrained", facecolor="white")
        FigureCanvasAgg(fig)
        axs = fig.subplots(1, n, squeeze=False)[0]
        return fig, axs

    handles = [Patch(color=c, label=k.title()) for k, c in colors.items()]
    fig, axs = make_fig((7.3 * len(splits), 5), len(splits))
    for ax, split in zip(axs, splits):
        def take(scope, label, metric):
            return indexed[(split, scope, label, metric)]
        data = [take("overall", "", "accuracy"), take("overall", "", "macro_f1"),
                take("target", target, "recall"), take("target", target, "misclassified_rate")]
        count = take("target", target, "misclassified_count")
        population = take("target", target, "support")["baseline"]
        bars(ax, ["Accuracy", "Macro F1", f"{target} recall", f"{target} → {mistaken_as}"],
             data, [None, None, None, {k: f" ({count[k]}/{population})" for k in colors}])
        ax.set_title(f"{'Held-out test' if split == 'test' else 'Validation'}  ·  "
                     f"{take('overall', '', 'support')['baseline']:,} images", loc="left",
                     weight="bold", fontsize=13, pad=12)
        ax.set_xlabel("Score × 100   |   Lower is better for the error rate (last row)", fontsize=9)
    fig.suptitle("CNN comparison on matched images", weight="bold", fontsize=17)
    axs[0].legend(handles=handles, loc="lower center", bbox_to_anchor=(.46, -.29), ncol=2,
                  frameon=False)
    fig.savefig(output_dir / "comparison.png", dpi=150, bbox_inches="tight")

    split = "test" if "test" in splits else "val"
    fig, axs = make_fig((13.5, 5.1), 3)
    for ax, metric in zip(axs, ("precision", "recall", "f1")):
        data = [indexed[(split, "per_class", c, metric)] for c in classes]
        bars(ax, classes, data)
        ax.set_title(metric.upper() if metric == "f1" else metric.title(), loc="left",
                     weight="bold", fontsize=13, pad=12)
        ax.set_xlabel("Score × 100", fontsize=9)
    fig.suptitle(f"Performance by true class  ·  {'held-out test' if split == 'test' else 'validation'}",
                 weight="bold", fontsize=17)
    axs[1].legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, -.27), ncol=2,
                  frameon=False)
    fig.savefig(output_dir / "class_metrics.png", dpi=150, bbox_inches="tight")


def compare_runs(baseline_root, improved_root, output_dir, target="meningioma", mistaken_as="notumor"):
    """核实两次实验使用相同数据后生成 JSON、CSV 和两幅对比图，返回汇总字典。"""
    baseline_root, improved_root, output_dir = map(Path, (baseline_root, improved_root, output_dir))
    if baseline_root.resolve() == improved_root.resolve():
        raise ValueError("请选择两个不同的实验目录")
    if output_dir.resolve().is_relative_to(baseline_root.resolve()):
        raise ValueError("请将比较文件保存在原实验之外，防止改变基线结果")
    bm, bc, bs = _read_run(baseline_root)
    im, ic, result = _read_run(improved_root)
    for key in ("class_names", "dataset_sha256", "splits", "channels", "image_size"):
        if bm[key] != im[key]:
            raise ValueError(f"两次实验的 {key} 不同，不能直接比较")
    classes = bm["class_names"]
    if target == mistaken_as or target not in classes or mistaken_as not in classes:
        raise ValueError(f"须指定清单中两个不同标签，可选 {classes}")
    splits = [s for s in ("val", "test") if bm["splits"].get(s)]
    if "val" not in splits:
        raise ValueError("清单没有验证集")
    rows = []
    def add(split, scope, label, metric, before, after, unit="fraction"):
        rows.append(dict(split=split, scope=scope, label=label, metric=metric, unit=unit,
                         baseline=before, improved=after, delta=after-before))
    i, j = classes.index(target), classes.index(mistaken_as)
    for split in splits:
        if split not in bs or split not in result:
            raise ValueError(f"至少一个实验缺少 {split} 结果")
        before, after = bs[split], result[split]
        for metrics in (before, after):
            _check_metrics(metrics, classes, bm["splits"][split])
        for m in ("accuracy", "macro_f1", "support"):
            add(split, "overall", "", m, before[m], after[m], "images" if m == "support" else "fraction")
        for c in classes:
            for m in ("precision", "recall", "f1", "support"):
                add(split, "per_class", c, m, before["per_class"][c][m], after["per_class"][c][m],
                    "images" if m == "support" else "fraction")
        support = before["per_class"][target]["support"]
        n1, n2 = [metrics["confusion_matrix"][i][j] for metrics in (before, after)]
        add(split, "target", target, "support", support, support, "images")
        add(split, "target", target, "recall", before["per_class"][target]["recall"],
            after["per_class"][target]["recall"])
        add(split, "target", target, "misclassified_count", n1, n2, "images")
        add(split, "target", target, "misclassified_rate", n1/support, n2/support)
    out = dict(class_names=classes, dataset_sha256=bm["dataset_sha256"], target=target,
               mistaken_as=mistaken_as, baseline_best_epoch=bs["best_epoch"],
               improved_best_epoch=result["best_epoch"], baseline_manifest_sha256=bc["manifest_sha256"],
               improved_manifest_sha256=ic["manifest_sha256"], splits=splits,
               notes=["misclassified_rate = count(true target, predicted mistaken_as) / count(true target)",
                      "delta = improved - baseline; multiply fraction deltas by 100 for percentage points"],
               rows=rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    _draw(rows, classes, splits, target, mistaken_as, output_dir)
    (output_dir/"comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                               allow_nan=False) + "\n", encoding="utf-8")
    with (output_dir/"comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        # CSV 的目标行也带误判类别，脱离 JSON 仍可解释。
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "mistaken_as"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "mistaken_as": mistaken_as if row["metric"].startswith("misclassified_") else ""})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--improved", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target", default="meningioma")
    parser.add_argument("--mistaken-as", default="notumor")
    args = parser.parse_args()
    try:
        compare_runs(args.baseline, args.improved, args.output_dir, args.target, args.mistaken_as)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"比较失败：{exc}\n")
    print(f"对比表格和图表已保存至 {args.output_dir}")
