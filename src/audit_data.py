"""Kiểm tra ảnh, nhãn và mặt nạ, ghi data/audit.csv cùng 8 ví dụ train."""
import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.data import CSV_PATH, read_manifest, read_pair, tint


def official_labels(root):
    labels = {}
    for name in ("trainval", "test"):
        for line in (root / "annotations" / f"{name}.txt").read_text().splitlines():
            key, breed, species, _ = line.split()
            if key in labels:
                raise ValueError(f"Duplicate Oxford ID: {key}")
            labels[key] = (name, breed, {"1": "cat", "2": "dog"}[species])
    return labels


def check_row(row, root, labels):
    record = {"image_id": row["image_id"], "split": row["split"], "label": row["label"]}
    try:
        if labels.get(row["image_id"]) != (row["original_split"], row["breed_id"], row["label"]):
            raise ValueError("Oxford split, breed or species mismatch")
        image, mask = read_pair(row, root)
        fg, bg = (np.mean(mask == code) for code in (1, 2))
        record.update(width=image.width, height=image.height, foreground=f"{fg:.6f}",
                      background=f"{bg:.6f}")
        if min(fg, bg) < 0.05:
            raise ValueError("Foreground or background below 5%")
        record["status"] = "ok"
    except (OSError, ValueError) as exc:
        record.update(status="error", error=str(exc).replace(str(root), "data"))
    return record


def main():
    root = CSV_PATH.parent
    rows = read_manifest()
    labels = official_labels(root)
    fields = ["image_id", "split", "label", "width", "height", "foreground",
              "background", "status", "error"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda row: check_row(row, root, labels), rows))
    with (root / "audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(records)
    errors = sum(r["status"] != "ok" for r in records)
    if errors:
        raise SystemExit(f"{errors} invalid pairs. See data/audit.csv")
    examples = root / "examples"
    examples.mkdir(exist_ok=True)
    for row in [r for r in rows if r["split"] == "train"][:8]:
        image, mask = read_pair(row, root)
        tint(image, mask, row["bg_A"]).save(examples / f"{row['image_id']}.png")
    print(f"PASS: {len(records)} pairs, 8 train previews")


if __name__ == "__main__":
    main()
