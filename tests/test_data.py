"""python -m unittest tests.test_data (chỉ bài kiểm tích hợp cần ảnh thật)."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.audit_predictions import check_predictions
from src.data import CONFIG, CSV_PATH, PetDataset, read_manifest, tint
from src.train_resnet import make_dataset


class TestData(unittest.TestCase):
    def test_background_only(self):
        original = np.full((1, 3, 3), 100, dtype=np.uint8)
        image = Image.fromarray(original)
        mask = np.array([[1, 2, 3]], dtype=np.uint8)
        for variant, expected in [("blue", [53, 99, 201]), ("orange", [212, 111, 42])]:
            actual = np.array(tint(image, mask, variant))
            np.testing.assert_array_equal(actual[mask != 2], original[mask != 2])
            np.testing.assert_array_equal(actual[0, 1], expected)
        np.testing.assert_array_equal(tint(image, mask, "original"), original)

    def test_splits_and_order(self):
        a = make_dataset("train", "bg_A", 224)
        b = make_dataset("train", "bg_B", 224)
        self.assertEqual(len(a), 2000)
        self.assertEqual([r["image_id"] for r, _ in a.samples], [r["image_id"] for r, _ in b.samples])
        self.assertEqual(sum(x != y for (_, x), (_, y) in zip(a.samples, b.samples)), 800)
        for split, n, variants in [("val", 600, ["blue", "orange"]),
                                   ("test", 6000, ["original", "blue", "orange"])]:
            ds = PetDataset(split, "bg_A", 128)
            self.assertEqual(len(ds), n)
            self.assertEqual([v for _, v in ds.samples], variants * (n // len(variants)))
        smoke = PetDataset("train", "bg_B", 224, smoke=True)
        self.assertEqual(len(smoke), 24)
        self.assertEqual([r for r, _ in smoke.samples[::3]], [r for r, _ in a.samples[:8]])

    def test_duplicate_id(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            lines = CSV_PATH.read_text(encoding="utf-8-sig").splitlines()
            lines[-1] = lines[1]
            path.write_text("\n".join(lines), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_manifest(path)

    @unittest.skipUnless((CSV_PATH.parent / "images").exists(), "Run python -m src.download_data")
    def test_train_batches(self):
        for name, cfg in CONFIG["models"].items():
            size = cfg["image_size"]
            ds = PetDataset("train", cfg["bg_column"], size)
            ids, x, y, variants = next(iter(DataLoader(ds, batch_size=8)))
            self.assertEqual(x.shape, (8, 3, size, size), name)
            self.assertEqual(x.dtype, torch.float32)
            self.assertTrue(torch.isfinite(x).all())
            self.assertEqual(y.tolist(), [1, 0, 1, 0, 1, 0, 0, 1])
            self.assertEqual(ids[1], "Bengal_121")
            self.assertEqual(variants[2], "blue" if name == "ResNet-B" else "orange")

    def test_predictions(self):
        labels = {r["image_id"]: CONFIG["classes"].index(r["label"])
                  for r in read_manifest() if r["split"] == "test"}
        rows = [[m, k, v, y, 0, 0.6] for m in CONFIG["models"]
                for k, y in labels.items() for v in CONFIG["variants"]]
        with tempfile.TemporaryDirectory() as folder:
            source, audit = (Path(folder) / n for n in ("predictions.csv", "audit.csv"))

            def run(records):
                with source.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["model", "image_id", "variant", "y_true", "y_pred", "p_cat"])
                    writer.writerows(records)
                return check_predictions(source, audit, labels)

            self.assertEqual(run(rows[::-1]), 18000)
            self.assertEqual(len(audit.read_text().splitlines()), 10)
            for col, bad, why in [(1, "Bengal_121", "non-test"), (3, 1 - rows[0][3], "y_true"),
                                  (5, "nan", "p_cat")]:
                altered = rows[0].copy()
                altered[col] = bad
                with self.assertRaisesRegex(ValueError, why):
                    run([altered] + rows[1:])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                run(rows[:-1] + [rows[0]])
            with self.assertRaisesRegex(ValueError, "missing"):
                run(rows[1:])


if __name__ == "__main__":
    unittest.main()
