"""读取有显式目录标签的 MRI 切片；划分清单使用相对路径，可随数据一起迁移。"""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
_SPLIT_NAMES = {
    "train": "train", "training": "train", "val": "val", "validation": "val",
    "test": "test", "testing": "test",
}


def _resized(image, image_size, channels):
    """image_size 统一为 (高, 宽)，Pillow 的 resize 接收 (宽, 高)。"""
    if channels not in (1, 3) or len(image_size) != 2 or min(image_size) < 1:
        raise ValueError("channels 必须为 1 或 3，image_size 必须为两个正整数。")
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError("仅支持单帧切片。请先按相同窗宽窗位导出单帧 8 位图像。")
    if image.mode in {"I", "F"} or image.mode.startswith("I;16"):
        raise ValueError("高位深图像须先统一窗宽窗位，再导出为 8 位切片。")
    im = ImageOps.exif_transpose(image).convert("L" if channels == 1 else "RGB")
    return im.resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)


def preprocess_image(image, image_size=(128, 128), channels=1, augment=False, *,
                     rotation_degrees=8., brightness_jitter=0., contrast_jitter=0., hflip_prob=0.):
    """训练/评估/推理共用的预处理，输出 C×H×W 的 float32 张量，范围 [-1, 1]。"""
    im = _resized(image, image_size, channels)
    if augment:
        if rotation_degrees:
            angle = (torch.rand(()).item() * 2 - 1) * rotation_degrees
            im = im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
        # 若任务需保留解剖左右信息，请保持 hflip_prob=0（默认）。
        if hflip_prob and torch.rand(()).item() < hflip_prob:
            im = ImageOps.mirror(im)
        for strength, transform in ((brightness_jitter, ImageEnhance.Brightness),
                                    (contrast_jitter, ImageEnhance.Contrast)):
            if strength:
                factor = 1. + (torch.rand(()).item() * 2 - 1) * strength
                im = transform(im).enhance(factor)
    array = np.array(im, dtype=np.float32)
    if channels == 1:
        array = array[:, :, None]
    return torch.from_numpy(array.transpose(2, 0, 1)).div_(127.5).sub_(1.0)


def _dirs(path):
    return sorted((p for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")), key=lambda p: p.name)


def _check_loose(folder):
    loose = next((p for p in folder.iterdir() if p.is_file() and
                  p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")), None)
    if loose:
        raise ValueError(f"发现无类别目录标签的图像 {loose}。请将所有图像放入对应类别目录。")


def _layout(root):
    if not root.is_dir():
        raise ValueError(f"数据目录不存在或不是文件夹：{root}。请通过 --data-dir 指定数据根目录。")
    _check_loose(root)
    subdirs = _dirs(root)
    if not subdirs:
        raise ValueError(f"找不到有效标签目录：{root}。需要四个类别子目录或 Training/Testing。")
    split_dirs = {}
    if any(p.name.lower() in _SPLIT_NAMES for p in subdirs):
        for p in subdirs:
            split = _SPLIT_NAMES.get(p.name.lower())
            if split is None or split in split_dirs:
                raise ValueError(f"划分目录名称冲突或与类别目录混用：{p}")
            split_dirs[split] = p
        if "train" not in split_dirs:
            raise ValueError(f"{root} 缺少 Training/train 目录。")
    else:
        split_dirs = {"train": root}
    names = [p.name for p in _dirs(split_dirs["train"])]
    if len(names) != 4 or len({n.casefold() for n in names}) != 4:
        raise ValueError(f"本项目要求恰好 4 个不同的显式类别目录；实际在 {split_dirs['train']} 发现 {names}。")
    for folder in split_dirs.values():
        _check_loose(folder)
        actual = [p.name for p in _dirs(folder)]
        if actual != names:
            raise ValueError(f"标签不一致：{folder} 中为 {actual}，期望 {names}。")
    return split_dirs, names


def _scan(root, split_dirs, names, image_size, channels):
    """完整解码每张图。按确定性预处理后的像素去重，防止相同模型输入跨集合。"""
    grouped = defaultdict(list)
    fingerprint = hashlib.sha256()
    raw = {s: Counter() for s in split_dirs}
    for split, folder in sorted(split_dirs.items()):
        for index, name in enumerate(names):
            base = folder / name
            paths = sorted((p for p in base.rglob("*") if p.is_file()
                           and p.suffix.lower() in IMAGE_EXTENSIONS
                           and not any(part.startswith(".") for part in p.relative_to(base).parts)),
                           key=lambda p: p.relative_to(base).as_posix())
            if not paths:
                raise ValueError(f"类别目录为空或无支持的图像：{base}（支持 {', '.join(sorted(IMAGE_EXTENSIONS))}）。")
            for p in paths:
                try:
                    with Image.open(p) as image:
                        pixels = _resized(image, image_size, channels)
                        digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                except (OSError, ValueError, Image.DecompressionBombError, SyntaxError) as exc:
                    raise ValueError(f"无法读取或处理图像 {p}：{exc}") from exc
                rel = p.relative_to(root).as_posix()
                fingerprint.update(json.dumps([rel, digest], ensure_ascii=False).encode("utf-8") + b"\n")
                grouped[digest].append((split, rel, index))
                raw[split][name] += 1
    return grouped, fingerprint.hexdigest(), raw


def _counts(rows, names):
    counter = Counter(idx for _, idx in rows)
    return {name: counter[i] for i, name in enumerate(names)}


def prepare_splits(cfg, manifest_path=None):
    """生成或复用清单；复用时重新校验目录、图像输入、类别与划分成员。"""
    root = Path(cfg.data_dir).expanduser()
    path = Path(manifest_path) if manifest_path is not None else None
    saved = None
    if path is not None and path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (saved["schema_version"] != 1 or saved["image_size"] != list(cfg.image_size)
                    or saved["channels"] != cfg.channels):
                raise ValueError("版本、图像尺寸或通道与当前设置不一致")
            seed, fraction = int(saved["seed"]), float(saved["val_fraction"])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"无法复用划分清单 {path}：{exc}") from exc
    else:
        seed, fraction = int(cfg.seed), float(cfg.val_fraction)
    if not 0 < fraction < 1:
        raise ValueError("val_fraction 须在 0 和 1 之间。")

    split_dirs, names = _layout(root)
    grouped, fingerprint, raw = _scan(root, split_dirs, names, cfg.image_size, cfg.channels)
    splits = {s: [] for s in ("train", "val", "test")}
    excluded = {"conflicting_labels": [], "duplicate_input": []}
    priority = {"test": 0, "val": 1, "train": 2}
    cross_split_groups = 0
    for group in grouped.values():
        if len({s for s, _, _ in group}) > 1:
            cross_split_groups += 1
        if len({i for _, _, i in group}) > 1:
            # 相同输入标签矛盾，整组隔离，原始数据保持不变。
            excluded["conflicting_labels"].extend(sorted(p for _, p, _ in group))
            continue
        entries = sorted(group, key=lambda e: (priority[e[0]], e[1]))
        split, rel, idx = entries[0]
        splits[split].append([rel, idx])
        excluded["duplicate_input"].extend(p for _, p, _ in entries[1:])

    if "val" not in split_dirs:
        rng = random.Random(seed)
        train_rows = splits["train"]
        splits["train"] = []
        for i, name in enumerate(names):
            rows = sorted(row for row in train_rows if row[1] == i)
            if len(rows) < 2:
                raise ValueError(f"{name} 训练目录只剩 {len(rows)} 张标签明确且输入唯一的图像，无法划分训练/验证集。")
            rng.shuffle(rows)
            nval = min(len(rows) - 1, max(1, round(len(rows) * fraction)))
            splits["val"].extend(rows[:nval])
            splits["train"].extend(rows[nval:])
    for split, rows in splits.items():
        rows.sort()
        if split != "test" or "test" in split_dirs:
            missing = [name for name, n in _counts(rows, names).items() if n == 0]
            if missing:
                raise ValueError(f"排除重复和标签冲突后 {split} 缺少类别 {missing}。请检查数据。")

    manifest = {
        "schema_version": 1, "class_names": names, "image_size": list(cfg.image_size),
        "channels": cfg.channels, "seed": seed, "val_fraction": fraction,
        "dataset_sha256": fingerprint, "splits": splits,
        "audit": {"raw_counts": {s: dict(c) for s, c in raw.items()},
                  "used_counts": {s: _counts(rows, names) for s, rows in splits.items()},
                  "cross_split_duplicate_groups": cross_split_groups,
                  "excluded_counts": {key: len(paths) for key, paths in excluded.items()},
                  "excluded_paths": {key: sorted(paths) for key, paths in excluded.items()}},
    }
    if saved is not None and saved != manifest:
        raise ValueError(f"实际数据或划分成员与 {path} 不符。请恢复原数据，或使用新的输出目录重新训练。")
    if path is not None and saved is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


class MRIDataset(Dataset):
    def __init__(self, cfg, rows, augment=False):
        self.root = Path(cfg.data_dir).expanduser()
        self.rows = rows
        self.size, self.channels, self.augment = cfg.image_size, cfg.channels, augment
        self.augment_params = {
            "rotation_degrees": getattr(cfg, "rotation_degrees", 8.),
            "brightness_jitter": getattr(cfg, "brightness_jitter", 0.),
            "contrast_jitter": getattr(cfg, "contrast_jitter", 0.),
            "hflip_prob": getattr(cfg, "hflip_prob", 0.),
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rel, label = self.rows[index]
        path = self.root / rel
        try:
            with Image.open(path) as image:
                x = preprocess_image(image, self.size, self.channels, self.augment, **self.augment_params)
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError) as exc:
            raise ValueError(f"读取切片失败 {path}：{exc}") from exc
        return x, label


def _seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loaders(cfg, manifest):
    """为每个模型重新调用可重置 shuffle 顺序；仅训练集 shuffle/启用可选增强。"""
    result = {}
    for split, rows in manifest["splits"].items():
        if not rows:
            continue
        generator = torch.Generator().manual_seed(cfg.seed)
        data = MRIDataset(cfg, rows, augment=(split == "train" and cfg.augment))
        result[split] = DataLoader(
            data, batch_size=cfg.batch_size, shuffle=(split == "train"),
            num_workers=cfg.num_workers, worker_init_fn=_seed_worker, generator=generator,
            pin_memory=torch.cuda.is_available(),
        )
    return result

