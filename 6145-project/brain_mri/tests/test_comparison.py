"""对比应取真实目标类全部图像作分母，并拒绝比较不同样本。"""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
from train_eval import metrics_from_confusion
from compare_runs import compare_runs


class ComparisonTests(unittest.TestCase):
    classes = ["glioma", "meningioma", "notumor", "pituitary"]

    def make_run(self, path, cm, first_path="a.png"):
        (path / "cnn").mkdir(parents=True)
        records = [[f"{i}-{j}.png", i] for i, row in enumerate(cm) for j in range(sum(row))]
        records[0][0] = first_path
        manifest = dict(class_names=self.classes, dataset_sha256="test-only", splits={
            "train": [], "val": records, "test": []}, channels=1, image_size=[128, 128])
        payload = json.dumps(manifest).encode()
        (path / "split.json").write_bytes(payload)
        (path / "config.json").write_text(json.dumps({
            "classes": self.classes, "manifest_sha256": hashlib.sha256(payload).hexdigest()}))
        summary = {"model_name": "cnn", "best_epoch": 1,
                   "val": metrics_from_confusion(torch.tensor(cm), self.classes)}
        (path / "cnn" / "summary.json").write_text(json.dumps(summary))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.before, self.after, self.out = [Path(self.tmp.name)/p for p in ("before", "after", "out")]
        self.cm = [[1, 0, 0, 0], [1, 1, 2, 0], [0, 0, 2, 0], [0, 0, 0, 2]]
        self.make_run(self.before, self.cm)

    def test_matched_comparison(self):
        self.cm[1] = [1, 2, 1, 0]
        self.make_run(self.after, self.cm)
        data = compare_runs(self.before, self.after, self.out)
        stats = {x["metric"]: x for x in data["rows"] if x["scope"] == "target"}
        self.assertEqual(stats["support"]["baseline"], 4)
        self.assertEqual(stats["misclassified_count"]["delta"], -1)
        self.assertEqual(stats["misclassified_rate"]["baseline"], 0.5)
        self.assertEqual(stats["misclassified_rate"]["delta"], -0.25)
        self.assertEqual(stats["recall"]["improved"], 0.5)
        with (self.out/"comparison.csv").open(encoding="utf-8-sig") as f:
            items = list(csv.DictReader(f))
            self.assertEqual(len(items), len(data["rows"]))
            self.assertEqual(next(x["mistaken_as"] for x in items if x["metric"] == "misclassified_rate"), "notumor")
        self.assertTrue(all((self.out/f).stat().st_size for f in (
            "comparison.json", "comparison.png", "class_metrics.png")))

    def test_different_members_refused(self):
        self.make_run(self.after, self.cm, first_path="different.png")
        with self.assertRaisesRegex(ValueError, "splits"):
            compare_runs(self.before, self.after, self.out)
        self.assertFalse(self.out.exists())

    def test_matrix_support_mismatch_refused(self):
        self.make_run(self.after, self.cm)
        file = self.after/"cnn"/"summary.json"
        data = json.loads(file.read_text())
        data["val"]["confusion_matrix"][1][2] += 1
        file.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "行总计"):
            compare_runs(self.before, self.after, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
