"""加载课程工程的权重，对单图或整个目录作四分类预测。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def predict_images(checkpoint, input_path, batch_size=32, device=None):
    """返回记录列表；每项包含路径、预测类别、softmax 分数和各类别概率。"""
    import torch
    from PIL import Image
    from config import get_device
    from dataset import IMAGE_EXTENSIONS, preprocess_image
    from train_eval import load_checkpoint

    if batch_size < 1:
        raise ValueError("batch_size 必须为正数")
    source = Path(input_path).expanduser()
    if not source.exists():
        raise ValueError(f"找不到推理输入：{source}")
    paths = (sorted(p for p in source.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
             if source.is_dir() else [source])
    if not paths or any(p.suffix.lower() not in IMAGE_EXTENSIONS for p in paths):
        raise ValueError(f"输入中没有支持的图像。支持 {', '.join(sorted(IMAGE_EXTENSIONS))}")
    device = get_device() if device is None else torch.device(device)
    model, meta = load_checkpoint(Path(checkpoint), device)
    classes = meta["classes"]
    model.eval()
    records = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            block = paths[start:start + batch_size]
            tensors = []
            for p in block:
                try:
                    with Image.open(p) as im:
                        tensors.append(preprocess_image(im, tuple(meta["image_size"]), meta["channels"]))
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    raise ValueError(f"无法读取推理图像 {p}：{exc}") from exc
            scores = model(torch.stack(tensors).to(device)).softmax(1).cpu()
            for p, row in zip(block, scores):
                i = int(row.argmax())
                records.append(dict(path=str(p), predicted_class=classes[i],
                                    confidence=float(row[i]), probabilities=dict(zip(classes, row.tolist()))))
    return records


def predict_image(checkpoint, image_path, device=None):
    """Notebook 单图快捷函数。"""
    if not Path(image_path).is_file():
        raise ValueError(f"需要图像文件：{image_path}")
    return predict_images(checkpoint, image_path, batch_size=1, device=device)[0]


def add_predict_args(parser):
    parser.add_argument("--checkpoint", required=True, type=Path, help="本工程生成的 best.pth")
    parser.add_argument("--input", required=True, type=Path, help="单张图像或图像目录（含子目录）")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--json-out", type=Path, help="将全部结果写入 UTF-8 JSON，省略时打印结果")


def run_predict(args):
    records = predict_images(args.checkpoint, args.input, args.batch_size)
    payload = json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False)
    if args.json_out is None:
        print(payload)
    else:
        target = args.json_out
        if target.suffix.lower() != ".json":
            raise ValueError("--json-out 需要使用 .json 扩展名")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload, encoding="utf-8")
        print(f"已保存 {len(records)} 条预测到 {target}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_predict_args(parser)
    try:
        run_predict(parser.parse_args())
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"推理失败：{exc}\n")
