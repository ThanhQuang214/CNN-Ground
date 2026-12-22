"""Chạy thử train() của src/train_resnet.py trên dữ liệu giả, chưa cần src/data.py của TV1.

Chạy từ thư mục gốc:  python -m tests.test_train_resnet   (cần runs/init.pt)
"""
import csv
import json
import tempfile
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.common import load_config
from src.train_resnet import HISTORY_COLUMNS, train

EPOCHS = 3


class FakePets(Dataset):
    """Giả lập bộ đọc của TV1: mỗi mẫu (image_id, ảnh 3x64x64, y_true, variant).

    Ảnh 64x64 cho nhanh: ResNet nhận mọi cỡ >= 32 nhờ lớp avgpool thích nghi.
    """

    def __init__(self, n_images, variants):
        self.items = [(f"img{i}", i % 2, v) for i in range(n_images) for v in variants]
        self.images = torch.randn(len(self.items), 3, 64, 64, generator=torch.Generator().manual_seed(0))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, y, variant = self.items[i]
        return image_id, self.images[i], y, variant


def run(model_name, out_dir):
    cfg = load_config()
    cfg["models"][model_name]["max_epochs"] = EPOCHS
    train_ds = FakePets(12, ["blue"])
    val_ds = FakePets(6, ["original", "blue", "orange"])  # có original để kiểm tra nó bị bỏ qua
    return train(model_name, cfg, train_ds, val_ds, out_dir, workers=0, expected_val=12)


def test_train_outputs_and_fairness():
    with tempfile.TemporaryDirectory() as tmp:
        runs = {name: run(name, Path(tmp) / name) for name in ("ResNet-A", "ResNet-B")}
        for name, run_cfg in runs.items():
            out = Path(tmp) / name
            assert (out / "best.pt").exists()
            with open(out / "history.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            assert list(rows[0]) == HISTORY_COLUMNS and len(rows) == EPOCHS
            accs = [float(r["val_acc"]) for r in rows]
            assert run_cfg["selected_epoch"] == accs.index(max(accs)) + 1, "must pick earliest best epoch"
            assert run_cfg["n_val_color"] == 12, "original variant must be skipped in val"
            assert json.loads((out / "config.json").read_text(encoding="utf-8")) == run_cfg

        # Cùng dữ liệu giả + cùng seed + cùng init.pt -> mọi thứ trùng, trừ tên mạng và cột màu.
        a, b = runs["ResNet-A"], runs["ResNet-B"]
        diff = {k for k in a if a[k] != b[k]}
        assert diff == {"model", "bg_column"}, f"A/B runs differ in {diff}"
        print(f"  selected epoch {a['selected_epoch']}, val_acc {a['val_acc']:.4f}, "
              f"order hash {a['data_order_sha256'][0][:12]}")


if __name__ == "__main__":
    test_train_outputs_and_fairness()
    print("PASS test_train_outputs_and_fairness")
