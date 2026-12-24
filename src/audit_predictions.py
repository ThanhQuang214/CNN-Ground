"""N5-1. Kiểm tra tệp dự đoán của TV4 mà không chạy lại mô hình."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from src.common import ROOT
from src.data import CONFIG, read_manifest


def check_predictions(path, output, expected):
    """expected ánh xạ image_id test sang y_true. Dừng nếu bất kỳ mạng nào thiếu cặp."""
    models = CONFIG["models"]
    variants = CONFIG["variants"]
    seen = set()
    counts = Counter()
    problems = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"model", "image_id", "variant", "y_true", "y_pred", "p_cat"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing columns: {required.difference(reader.fieldnames or ())}")
        for line, row in enumerate(reader, 2):
            model, key, variant = row["model"], row["image_id"], row["variant"]
            triple = (model, key, variant)
            try:
                p = float(row["p_cat"])
            except (TypeError, ValueError):
                p = float("nan")
            if model not in models or variant not in variants or key not in expected:
                error = "unexpected model, variant or non-test ID"
            elif triple in seen:
                error = "duplicate key"
            elif row["y_true"] != str(expected[key]):
                error = "wrong y_true"
            elif row["y_pred"] not in ("0", "1") or not 0 <= p <= 1:
                error = "invalid y_pred or p_cat"
            else:
                seen.add(triple)
                counts[model, variant] += 1
                continue
            problems.append(f"line {line}: {error} {triple}")

    for model in models:
        for variant in variants:
            missing = [key for key in expected if (model, key, variant) not in seen]
            if missing:
                problems.append(f"{model} {variant}: missing {len(missing)} IDs, e.g. {missing[0]}")
    if problems:
        raise ValueError(f"{len(problems)} audit issues\n" + "\n".join(problems[:10]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "variant", "unique_test_ids", "status"])
        for model in models:
            for variant in variants:
                writer.writerow([model, variant, counts[model, variant], "ok"])
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "results/predictions.csv")
    args = parser.parse_args()
    if not args.csv.is_file():
        parser.error("Missing predictions.csv from TV4")
    expected = {r["image_id"]: CONFIG["classes"].index(r["label"])
                for r in read_manifest() if r["split"] == "test"}
    output = args.csv.with_name("audit.csv")
    if output.resolve() == args.csv.resolve():
        parser.error("Input file cannot be named audit.csv")
    count = check_predictions(args.csv, output, expected)
    print(f"PASS: {count} predictions, {len(expected)} IDs per model/variant -> {output}")


if __name__ == "__main__":
    main()
