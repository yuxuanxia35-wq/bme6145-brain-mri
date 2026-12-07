"""脑部 MRI 四分类课程工程命令行。可在 Notebook 中调用 main([...])。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import platform
from shutil import copyfile
import sys

from config import Config, get_device, improvement_defaults, seed_everything
from predict import add_predict_args, run_predict


def make_parser():
    d = Config()
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="从带标签目录训练、选权重并评估")
    t.add_argument("--model", choices=["mlp", "cnn", "both"], default="both")
    t.add_argument("--output-dir", type=Path, default=d.output_dir)
    t.add_argument("--image-size", type=int, nargs=2, metavar=("H", "W"), default=d.image_size)
    t.add_argument("--channels", type=int, choices=[1, 3], default=d.channels)
    t.add_argument("--seed", type=int, default=d.seed)
    t.add_argument("--val-fraction", type=float, default=d.val_fraction)
    imp = sub.add_parser("improve", help="复用基线划分，训练一次改进 CNN 并生成同集对比")
    imp.add_argument("--baseline-dir", type=Path, default=Path("example_run"),
                     help="已有基线实验根目录，直接包含 split.json 和 cnn/")
    di = improvement_defaults()
    imp.add_argument("--output-dir", type=Path, default=di.output_dir)
    imp.add_argument("--mistaken-as", default="notumor", help="需跟踪的误判去向标签")
    for cmd, defaults in ((t, d), (imp, di)):
        cmd.add_argument("--epochs", type=int, default=defaults.epochs)
        cmd.add_argument("--lr", type=float, default=defaults.lr)
        cmd.add_argument("--class-weighting", choices=("none", "balanced"), default=defaults.class_weighting,
                         help="balanced 使用训练集反频率权重 N/(K*n_c)")
        cmd.add_argument("--target-class", default=defaults.target_class)
        cmd.add_argument("--target-weight", type=float, default=defaults.target_weight,
                         help="训练损失中对指定类别再乘的正数")
        cmd.add_argument("--augment", action="store_true", default=defaults.augment)
        cmd.add_argument("--rotation-degrees", type=float, default=defaults.rotation_degrees)
        cmd.add_argument("--brightness-jitter", type=float, default=defaults.brightness_jitter)
        cmd.add_argument("--contrast-jitter", type=float, default=defaults.contrast_jitter)
        cmd.add_argument("--hflip-prob", type=float, default=defaults.hflip_prob)
    e = sub.add_parser("evaluate", help="从原划分清单复评最优权重")
    e.add_argument("--checkpoint", required=True, type=Path)
    e.add_argument("--manifest", type=Path, help="默认从权重所在实验目录查找 split.json")
    e.add_argument("--split", choices=["auto", "val", "test"], default="auto")
    e.add_argument("--output-dir", type=Path, help="复评目录（默认在权重旁）")
    for s in (t, e, imp):
        s.add_argument("--data-dir", type=Path, default=d.data_dir)
        s.add_argument("--batch-size", type=int, default=None if s is imp else d.batch_size)
        s.add_argument("--num-workers", type=int, default=d.num_workers)
    add_predict_args(sub.add_parser("predict", help="对单图或目录输出类别概率"))
    return p


def dump_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False),
                    encoding="utf-8")


def fresh_output_dir(path, data_dir):
    """对比结果保存在同一实验目录，重复执行不覆盖旧权重。"""
    path, root = Path(path).resolve(), Path(data_dir).resolve()
    if path.is_relative_to(root):
        raise ValueError("请将输出目录放在数据根目录之外，以免被识别为标签或样本")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        path = path / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True, exist_ok=True)
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_training(cfg, names, manifest_path, extra=None):
    import torch
    from dataset import prepare_splits, build_loaders
    from train_eval import fit

    print(f"扫描数据 {cfg.data_dir}，实验目录 {cfg.output_dir}", flush=True)
    manifest = prepare_splits(cfg, manifest_path)
    cfg.manifest_sha256 = digest(manifest_path)
    device = get_device()
    classes = manifest["class_names"]
    sizes = {k: len(v) for k, v in manifest["splits"].items()}
    print(f"设备 {device}；类别 {classes}；有效划分 {sizes}", flush=True)
    dump_json(cfg.output_dir / "config.json",
              {**asdict(cfg), "device": str(device), "python": platform.python_version(),
               "platform": platform.platform(), "torch": str(torch.__version__),
               "packages": {key: version(key) for key in ("numpy", "Pillow", "matplotlib")},
               "classes": classes, "split_counts": sizes, **(extra or {})})
    results = {}
    for name in names:
        seed_everything(cfg.seed)
        # 每个模型使用同一份清单和全新的随机生成器，避免第二次实验接续第一次的洗牌。
        loaders = build_loaders(cfg, manifest)
        results[name] = fit(name, cfg, loaders, classes, cfg.output_dir / name, device)
        dump_json(cfg.output_dir / "comparison.json", results)
    print(f"已保存实验汇总 {cfg.output_dir / 'comparison.json'}")
    return results


def train(args):
    cfg = Config(**{k: v for k, v in vars(args).items() if k in Config.__dataclass_fields__})
    cfg.output_dir = fresh_output_dir(cfg.output_dir, cfg.data_dir)
    names = ["mlp", "cnn"] if args.model == "both" else [args.model]
    return _run_training(cfg, names, cfg.output_dir / "split.json")


def improve(args):
    from train_eval import load_checkpoint

    baseline = args.baseline_dir.resolve()
    if args.output_dir.resolve().is_relative_to(baseline):
        raise ValueError("改进实验输出必须位于基线实验目录之外")
    source = baseline / "split.json"
    ckpt = baseline / "cnn" / "best.pth"
    base_cfg = json.loads((baseline / "config.json").read_text(encoding="utf-8"))
    base_summary = json.loads((baseline / "cnn" / "summary.json").read_text(encoding="utf-8"))
    split = json.loads(source.read_text(encoding="utf-8"))
    _, state = load_checkpoint(ckpt, "cpu")
    manifest_hash = digest(source)
    if (state["model_name"] != "cnn" or base_summary.get("model_name") != "cnn"
            or state.get("split_manifest_sha256") != manifest_hash
            or base_cfg.get("manifest_sha256") != manifest_hash
            or state["classes"] != split["class_names"]
            or state.get("epoch") != base_summary.get("best_epoch")):
        raise ValueError("基线 CNN 权重、配置、划分清单或最佳轮次不一致")
    for label in (args.target_class, args.mistaken_as):
        if label not in state["classes"]:
            raise ValueError(f"没有标签 {label!r}；可选标签为 {state['classes']}")
    if args.target_class == args.mistaken_as:
        raise ValueError("--target-class 与 --mistaken-as 应不同")
    overrides = {k: v for k, v in vars(args).items() if k in Config.__dataclass_fields__}
    if args.batch_size is None:
        overrides["batch_size"] = base_cfg["batch_size"]
    cfg = Config(**overrides, image_size=tuple(split["image_size"]), channels=split["channels"],
                 seed=base_cfg["seed"], val_fraction=split["val_fraction"])
    cfg.output_dir = fresh_output_dir(cfg.output_dir, cfg.data_dir)
    manifest_path = cfg.output_dir / "split.json"
    copyfile(source, manifest_path)  # 保留原清单字节及其 SHA-256，训练前重新扫描校验。
    protocol = dict(experiment="Improvement Experiment", baseline=baseline.name,
                    baseline_checkpoint_sha256=digest(ckpt), baseline_summary_sha256=digest(baseline / "cnn" / "summary.json"),
                    baseline_best_epoch=base_summary["best_epoch"], mistaken_as=args.mistaken_as,
                    initialization="from scratch", selection="highest validation macro-F1, then lowest validation loss")
    result = _run_training(cfg, ["cnn"], manifest_path, protocol)
    from compare_runs import compare_runs
    compare_runs(baseline, cfg.output_dir, cfg.output_dir / "comparison",
                 target=cfg.target_class, mistaken_as=args.mistaken_as)
    from paired_errors import write_target_transitions
    split_name = "test" if split["splits"].get("test") else "val"
    write_target_transitions(baseline, cfg.output_dir, cfg, split, split_name,
                             cfg.target_class, args.mistaken_as, get_device())
    print(f"改进前后指标和图表已保存至 {cfg.output_dir / 'comparison'}")
    return result


def evaluate(args):
    from dataset import prepare_splits, build_loaders
    from train_eval import load_checkpoint, evaluate_checkpoint

    device = get_device()
    checkpoint = args.checkpoint.resolve()
    _, meta = load_checkpoint(checkpoint, "cpu")
    manifest_path = args.manifest or checkpoint.parent.parent / "split.json"
    if not manifest_path.is_file():
        raise ValueError(f"找不到原实验划分清单 {manifest_path}。请通过 --manifest 指定原 split.json")
    if digest(manifest_path) != meta.get("split_manifest_sha256"):
        raise ValueError("划分清单与权重记录不匹配，请从同一实验目录选择权重和 split.json")
    cfg = Config(data_dir=args.data_dir, image_size=meta["image_size"], channels=meta["channels"],
                 batch_size=args.batch_size, num_workers=args.num_workers)
    seed_everything(cfg.seed)
    manifest = prepare_splits(cfg, manifest_path)
    loaders = build_loaders(cfg, manifest)
    split = ("test" if "test" in loaders else "val") if args.split == "auto" else args.split
    if split not in loaders:
        raise ValueError(f"此划分没有 {split} 集。单层目录仅有 train/val，可选 --split val")
    out = fresh_output_dir(args.output_dir or checkpoint.parent / "reevaluation", cfg.data_dir)
    scores = evaluate_checkpoint(checkpoint, loaders[split], manifest["class_names"], out, device, split)
    print(f"复评 {split}，accuracy={scores['accuracy']:.4f}，macro-F1={scores['macro_f1']:.4f}。结果在 {out}")
    return scores


def main(argv=None):
    args = make_parser().parse_args(argv)
    return {"train": train, "improve": improve, "evaluate": evaluate, "predict": run_predict}[args.command](args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        if isinstance(exc, ImportError):
            print("请确认 Python 环境，执行 python -m pip install -r requirements.txt", file=sys.stderr)
        sys.exit(2)
