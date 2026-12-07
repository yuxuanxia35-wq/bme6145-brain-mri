"""快速回归测试。测试图片是程序生成的像素矩阵，不代表 MRI。"""
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import Config
from dataset import build_loaders, prepare_splits
from models import build_model
from train_eval import metrics_from_confusion


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.data = self.base / "images"
        self.classes = ["alpha", "beta", "delta", "gamma"]

    def make_split(self, parent, n=4, seed=42):
        rng = np.random.default_rng(seed)
        for name in self.classes:
            folder = parent / name
            folder.mkdir(parents=True)
            for j in range(n):
                Image.fromarray(rng.integers(256, size=(19, 27), dtype=np.uint8)).save(folder / f"{j}.png")

    def test_flat_labels_and_portable_split(self):
        self.make_split(self.data)
        cfg = Config(data_dir=self.data, image_size=(24, 32), channels=3, batch_size=3)
        path = self.base / "split.json"
        manifest = prepare_splits(cfg, path)
        self.assertEqual(manifest["class_names"], self.classes)
        self.assertFalse(manifest["splits"].get("test"))
        train, val = [set(p for p, _ in manifest["splits"][s]) for s in ("train", "val")]
        self.assertFalse(train & val)
        self.assertEqual(len(train | val), 16)
        cfg.data_dir = self.data.rename(self.base / "moved")
        self.assertEqual(prepare_splits(cfg, path)["splits"], manifest["splits"])
        x, y = next(iter(build_loaders(cfg, manifest)["val"]))
        self.assertEqual(tuple(x.shape[1:]), (3, 24, 32))
        self.assertTrue(torch.all((x >= -1) & (x <= 1)))
        for name in ("cnn", "mlp"):
            self.assertEqual(tuple(build_model(name, (24, 32), 3, 4)(x).shape), (len(y), 4))

    def test_official_test_stays_separate(self):
        self.make_split(self.data / "train", seed=1)
        self.make_split(self.data / "test", n=1, seed=2)
        splits = prepare_splits(Config(data_dir=self.data))["splits"]
        for partition, prefix in (("train", "train/"), ("val", "train/"), ("test", "test/")):
            self.assertTrue(splits[partition])
            self.assertTrue(all(rel.startswith(prefix) for rel, _ in splits[partition]))

    def test_duplicates_and_conflicts(self):
        self.make_split(self.data / "train", n=6, seed=1)
        self.make_split(self.data / "test", n=2, seed=2)
        # 跨集合重复保留 test 侧；同一模型输入具有冲突标签时整组隔离。
        train_duplicate = self.data / "train/alpha/duplicate.png"
        shutil.copyfile(self.data / "test/alpha/0.png", train_duplicate)
        shutil.copyfile(self.data / "train/beta/1.png", self.data / "train/delta/conflict.png")
        manifest = prepare_splits(Config(data_dir=self.data))
        audit = manifest["audit"]
        self.assertEqual(audit["excluded_counts"], {"conflicting_labels": 2, "duplicate_input": 1})
        self.assertIn("train/alpha/duplicate.png", audit["excluded_paths"]["duplicate_input"])
        self.assertEqual(audit["cross_split_duplicate_groups"], 1)
        self.assertTrue(train_duplicate.is_file())

    def test_invalid_data(self):
        cfg = Config(data_dir=self.data)
        with self.assertRaises((ValueError, OSError)):
            prepare_splits(cfg)
        self.data.mkdir()
        Image.new("L", (10, 10)).save(self.data / "unlabeled.png")
        with self.assertRaises((ValueError, OSError)):
            prepare_splits(cfg)
        (self.data / "unlabeled.png").unlink()
        self.make_split(self.data)
        for p in (self.data / self.classes[0]).iterdir():
            p.unlink()
        with self.assertRaises((ValueError, OSError)):
            prepare_splits(cfg)
        (self.data / self.classes[0] / "bad.png").write_bytes(b"not an image")
        with self.assertRaises((ValueError, OSError)):
            prepare_splits(cfg)
        shutil.rmtree(self.data / self.classes[0])
        with self.assertRaises((ValueError, OSError)):
            prepare_splits(cfg)

    def test_metrics_use_true_rows(self):
        scores = metrics_from_confusion(torch.tensor([[2, 1], [0, 1]]), ["a", "b"])
        self.assertEqual(scores["accuracy"], 0.75)
        self.assertEqual(scores["per_class"]["a"]["precision"], 1)
        self.assertAlmostEqual(scores["per_class"]["a"]["recall"], 2/3)
        self.assertAlmostEqual(scores["per_class"]["b"]["f1"], 2/3)


if __name__ == "__main__":
    unittest.main()
