"""Tiện ích dùng chung cho cả nhóm: thư mục gốc, đọc config.json, đặt seed, băm tệp."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

# Thư mục gốc dự án (CNN+Ground/). Mọi đường dẫn trong config.json tính từ đây.
ROOT = Path(__file__).resolve().parents[1]


def load_config():
    with open(ROOT / "config.json", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # đặt seed cho CPU và mọi GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256(path):
    """Mã băm của tệp, dùng để chứng minh A và B nạp cùng một trọng số."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
