"""Bộ đọc Oxford-IIIT Pet dùng chung cho CNN, ResNet và đánh giá theo cặp."""
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from src.common import ROOT, load_config

CONFIG = load_config()
DATA = CONFIG["data"]
CSV_PATH = ROOT / DATA["csv"]
COLORS = {k: ImageColor.getrgb(v) for k, v in DATA["colors"].items()}


def read_manifest(path=CSV_PATH):
    """Kiểm tra cả ba tập trước khi huấn luyện. Không xáo trộn hay chia lại."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for r in rows:
        key = r["image_id"]
        if not re.fullmatch(r"[A-Za-z_]+_\d+", key) or key in seen:
            raise ValueError(f"Invalid or duplicate ID: {key}")
        seen.add(key)
        source = "test" if r["split"] == "test" else "trainval"
        if (r["original_split"] != source or r["image_path"] != f"images/{key}.jpg"
                or r["mask_path"] != f"annotations/trimaps/{key}.png"):
            raise ValueError(f"Wrong source or path: {key}")
        if r["split"] != "train" and (r["bg_A"], r["bg_B"]) != ("both", "both"):
            raise ValueError(f"Expected both colors: {key}")
    expected = {(s, label): n for s, n in [("train", 1000), ("val", 150), ("test", 1000)]
                for label in ("cat", "dog")}
    if Counter((r["split"], r["label"]) for r in rows) != expected:
        raise ValueError("Unexpected split or class counts")
    train = [r for r in rows if r["split"] == "train"]
    for label, blue_a in [("cat", 900), ("dog", 100)]:
        for column, blue in [("bg_A", blue_a), ("bg_B", 500)]:
            counts = Counter(r[column] for r in train if r["label"] == label)
            if counts != {"blue": blue, "orange": 1000 - blue}:
                raise ValueError(f"Wrong color counts for {label} {column}: {counts}")
    if sum(r["bg_A"] != r["bg_B"] for r in train) != 800:
        raise ValueError("Expected 800 changes between A and B")
    return rows


def read_pair(row, root=CSV_PATH.parent):
    with Image.open(root / row["image_path"]) as src:
        image = src.convert("RGB")
    with Image.open(root / row["mask_path"]) as src:
        mask = np.array(src)
    if mask.shape != (image.height, image.width) or mask.min() < 1 or mask.max() > 3:
        raise ValueError(f"Bad trimap for {row['image_id']}: {mask.shape}, RGB {image.size}")
    return image, mask


def tint(image, mask, variant):
    """Pha ở độ phân giải gốc, làm tròn tới số nguyên gần nhất (0,5 làm tròn lên)."""
    if variant == "original":
        return image
    pixels = np.array(image)
    bg = mask == DATA["mask_background_code"]
    weight = DATA["color_weight"]
    rgb = np.asarray(COLORS[variant], dtype=np.float32)
    pixels[bg] = (1 - weight) * pixels[bg] + weight * rgb + 0.5
    return Image.fromarray(pixels)


class PetDataset(Dataset):
    """Mỗi mẫu là (image_id, tensor RGB chuẩn hóa, nhãn số, tên phiên bản).

    Train lấy một màu theo cột, val lấy hai màu, test lấy cả ảnh gốc và hai màu.
    smoke=True chỉ dùng cho TV4 suy luận trên 8 ảnh train đầu tiên (24 mẫu).
    """

    def __init__(self, split, bg_column, image_size, *, smoke=False, csv_path=CSV_PATH):
        if split not in ("train", "val", "test") or bg_column not in ("bg_A", "bg_B"):
            raise ValueError(f"Invalid split or background column: {split}, {bg_column}")
        if smoke and split != "train":
            raise ValueError("Smoke evaluation requires train")
        self.root = Path(csv_path).parent
        rows = [r for r in read_manifest(csv_path) if r["split"] == split]
        self.samples = []
        for row in (rows[:8] if smoke else rows):
            if smoke or split == "test":
                variants = CONFIG["variants"]
            elif split == "val":
                variants = ("blue", "orange")
            else:
                variants = (row[bg_column],)
            self.samples.extend((row, v) for v in variants)
        self.transform = Compose([
            Resize((image_size, image_size)), ToTensor(),
            Normalize(DATA["imagenet_mean"], DATA["imagenet_std"]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row, variant = self.samples[index]
        image, mask = read_pair(row, self.root)
        x = self.transform(tint(image, mask, variant))
        return row["image_id"], x, CONFIG["classes"].index(row["label"]), variant
