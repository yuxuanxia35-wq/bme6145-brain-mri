"""改进实验的回归测试。内存张量及灰度图只用于检查计算流程。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app import make_parser
from config import Config
from dataset import build_loaders, preprocess_image
from train_eval import _train_epoch, evaluate, training_objective


class ImprovementTests(unittest.TestCase):
    def test_cli_defaults_keep_original_train(self):
        parser = make_parser()
        train = parser.parse_args(["train"])
        exp = parser.parse_args(["improve"])
        self.assertEqual(train.target_weight, 1.0)
        self.assertEqual((exp.epochs, exp.target_class, exp.target_weight), (12, "meningioma", 1.75))
        self.assertEqual((exp.num_workers, exp.augment, exp.hflip_prob), (0, False, 0.0))
        self.assertNotEqual(exp.baseline_dir, exp.output_dir)
        custom = parser.parse_args(["improve", "--class-weighting", "balanced", "--augment",
                                    "--brightness-jitter", "0.05", "--epochs", "5"])
        self.assertEqual((custom.class_weighting, custom.augment, custom.brightness_jitter,
                          custom.epochs), ("balanced", True, 0.05, 5))

    def test_weighted_training_and_unweighted_validation(self):
        # 标签顺序刻意与示例目录顺序不同，以检验权重按类名绑定。
        classes = ["notumor", "pituitary", "glioma", "meningioma"]
        labels = torch.tensor([3, 1, 2, 3, 1, 3, 0])
        scores = torch.tensor([[3., -1., 0., 1.], [-1., 1., 0., 3.], [4., 0., 2., 0.],
                               [2., 0., 1., -1.], [1., 0., 0., 1.], [0., 1., 0., 2.],
                               [3., 0., 2., 0.]])
        ds = TensorDataset(scores, labels)
        loader = DataLoader(ds, batch_size=3, shuffle=False)
        cfg = Config(class_weighting="balanced", target_weight=1.75)
        ce, info = training_objective(cfg, ds, classes, "cpu")
        expected = torch.tensor([7/4, 7/8, 7/4, 7/12*1.75])
        torch.testing.assert_close(ce.weight, expected)
        self.assertEqual(info["train_class_counts"], dict(zip(classes, (1, 2, 1, 3))))
        plain, _ = training_objective(Config(), ds, classes, "cpu")
        self.assertIsNone(plain.weight)
        with self.assertRaises(ValueError):
            training_objective(Config(target_class="unknown", target_weight=2), ds, classes, "cpu")
        # 固定为恒等变换以独立检验跨批次平均；最后一批仅一个样本。
        model = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(4))
        opt = torch.optim.SGD(model.parameters(), lr=0.)
        train_loss, _ = _train_epoch(model, loader, ce, opt, "cpu")
        self.assertAlmostEqual(train_loss, nn.functional.cross_entropy(scores, labels, weight=expected).item(), places=6)
        val, _ = evaluate(model, loader, classes, "cpu")
        self.assertAlmostEqual(val["loss"], nn.functional.cross_entropy(scores, labels).item(), places=6)

    def test_augmentation_changes_only_training_inputs(self):
        # 在同一非对称测试图上分别运行三种 loader，以逐像素检查变换。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stripe.png"
            Image.fromarray(np.tile(np.arange(24, dtype=np.uint8)*10, (16, 1))).save(path)
            manifest = {"splits": {split: [[path.name, 0]] for split in ("train", "val", "test")}}
            cfg = Config(data_dir=Path(tmp), image_size=(16, 24), augment=True,
                         rotation_degrees=0., hflip_prob=1.)
            loaders = build_loaders(cfg, manifest)
            with Image.open(path) as im:
                raw = preprocess_image(im, cfg.image_size)
            self.assertFalse(torch.equal(raw, raw.flip(-1)))
            for split, loader in loaders.items():
                x, _ = next(iter(loader))
                torch.testing.assert_close(x[0], raw.flip(-1) if split=="train" else raw)
            cfg.augment = False
            x, _ = next(iter(build_loaders(cfg, manifest)["train"]))
            torch.testing.assert_close(x[0], raw)

    def test_brightness_and_rotation_reproducible(self):
        rng = np.random.default_rng(10)
        image = Image.fromarray(rng.integers(0, 256, size=(36, 40), dtype=np.uint8))
        opts = dict(rotation_degrees=5, brightness_jitter=.05, contrast_jitter=.06)
        def transform():
            return preprocess_image(image, (36, 40), augment=True, **opts)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(52)
            x = transform()
            torch.manual_seed(52)
            torch.testing.assert_close(x, transform())
        self.assertTrue(torch.all((x >= -1) & (x <= 1)))
        self.assertFalse(torch.equal(x, preprocess_image(image, (36, 40))))


if __name__ == "__main__":
    unittest.main()
